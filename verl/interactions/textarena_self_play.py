"""Two-player self-play interaction backed by TextArena environments.

Designed to plug into ``SelfPlayAgentLoop``: each rollout opens an isolated
``textarena.Env`` instance, the agent loop drives both players via the same
training-policy LLM, and at game end the interaction returns a scalar reward
for the *learner role* (the side selected by the dataset row).

For text-judged games like ``Debate-v0`` we replace TextArena's default
OpenRouter jury with ``DummyJury`` (offline testing) or ``EnvServerJury``
(local vLLM via ``ENV_SERVER_URL`` / ``start_env_server.py``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import urllib.error
import urllib.request
from typing import Any
from uuid import uuid4

from .base import BaseInteraction

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


# --------------------------------------------------------------------------- #
# Hosted-LLM jury (drop-in for textarena.envs.utils.OpenRouterJury)
# --------------------------------------------------------------------------- #

JUROR_SYSTEM_PROMPT = (
    "You are a fair and impartial juror. You will be given a context and a list of "
    "possible options. Please select the single most appropriate option from the list, "
    "responding with only that exact option name (e.g., 'Affirmative', 'Negative')."
)

_VOTE_THINK_RE = re.compile(
    r"<(?:think|thinking|redacted_reasoning|redacted_thinking)>.*?"
    r"</(?:think|thinking|redacted_reasoning|redacted_thinking)>",
    flags=re.DOTALL | re.IGNORECASE,
)


def _strip_juror_reasoning_tags(text: str | None) -> str:
    if not text:
        return ""
    return _VOTE_THINK_RE.sub("", text).strip()


def _match_juror_option(text: str | None, options: list[str]) -> str | None:
    """Map free-form juror completion to one of ``options`` when possible."""
    if text is None or not options:
        return None
    chunks: list[str] = []
    stripped = _strip_juror_reasoning_tags(text)
    if stripped:
        chunks.append(stripped)
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if len(lines) >= 2:
            chunks.append(lines[-1])
        for cand in list(chunks):
            if ":" in cand:
                tail = cand.split(":")[-1].strip().strip("\"'")
                if tail:
                    chunks.append(tail)
    for cand in chunks:
        cl = cand.lower().strip().strip("\"'").strip()
        if not cl:
            continue
        for option in options:
            if cl == option.lower():
                return option
        for option in options:
            if option.lower() in cl:
                return option
    return None


class EnvServerJury:
    """TextArena-compatible jury that votes via the hosted env_server vLLM.

    Matches ``OpenRouterJury`` constructor signature ``(jury_size, options, **kwargs)``
    so it can be passed as ``jury_class=`` to ``textarena.make(...)`` without any
    further wiring. Reads HTTP target + juror model from environment variables
    populated by ``scripts/start_env_server.py``: ``ENV_SERVER_URL`` and
    ``ENV_MODEL_ID``. Override with class attributes if needed.
    """

    REQUEST_TIMEOUT_S: float = 30.0
    TEMPERATURE: float = 0.0
    MAX_TOKENS: int = 32

    def __init__(self, jury_size: int, options: list[str], **_unused: Any) -> None:
        # Read at construction time: Ray workers may import this module before
        # ``ENV_SERVER_*`` is visible, and class-level ``os.environ`` reads would
        # freeze empty values. Using ``model=default`` against vLLM yields 404.
        self._env_server_url = os.environ.get("ENV_SERVER_URL", "").strip()
        self._juror_model = os.environ.get("ENV_MODEL_ID", "").strip()
        if not self._env_server_url:
            raise RuntimeError(
                "EnvServerJury requires ENV_SERVER_URL to be set in the environment."
            )
        self.jury_size = int(jury_size)
        self.options = list(options)

    def _create_juror_prompt(self, context: str) -> str:
        options_formatted = ", ".join([f"'{option}'" for option in self.options])
        return (
            f"Based on the following context, choose the single best option.\n\n"
            f"Context: {context}\n\n"
            f"Options: {options_formatted}\n\n"
            f"Please respond with only one of the above options."
        )

    def _post_chat_completion(
        self, request_body: dict[str, Any]
    ) -> tuple[str | None, dict[str, Any] | None]:
        """POST JSON body; return (assistant text, parsed JSON body or None)."""
        url = f"{self._env_server_url.rstrip('/')}/chat/completions"
        body = json.dumps(request_body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.REQUEST_TIMEOUT_S) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            text = payload["choices"][0]["message"]["content"]
            return text, payload
        except urllib.error.HTTPError as exc:
            # Fail fast when the judge endpoint/model is not found.
            if exc.code == 404:
                raise RuntimeError(
                    f"EnvServerJury received HTTP 404 from {url}. "
                    "Judge endpoint/model not found; aborting run."
                ) from exc
            logger.warning("EnvServerJury request failed: %r", exc)
            return None, None
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
            logger.warning("EnvServerJury request failed: %r", exc)
            return None, None

    def evaluate(self, context: str) -> dict[str, float]:
        """Run ``jury_size`` independent juror queries; return normalized vote counts."""
        counts: dict[str, int] = {option: 0 for option in self.options}
        casted = 0
        prompt = self._create_juror_prompt(context)
        messages = [
            {"role": "system", "content": JUROR_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        juror_samples: list[dict[str, Any]] = []

        model = self._juror_model
        if not model:
            logger.warning(
                "EnvServerJury: ENV_MODEL_ID is unset; vLLM may reject the request."
            )
            model = "default"

        for juror_i in range(self.jury_size):
            msg_snapshot = [{"role": m["role"], "content": m["content"]} for m in messages]
            request_body: dict[str, Any] = {
                "model": model,
                "messages": msg_snapshot,
                "temperature": self.TEMPERATURE,
                "max_tokens": self.MAX_TOKENS,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            text, api_response = self._post_chat_completion(request_body)
            chosen = _match_juror_option(text, self.options)
            if chosen is not None:
                counts[chosen] += 1
                casted += 1
            juror_samples.append(
                {
                    "juror_index": juror_i,
                    "messages": msg_snapshot,
                    "api_request": dict(request_body),
                    "api_response": api_response,
                    "raw_response": text,
                    "parsed_option": chosen,
                }
            )

        if casted > 0:
            result = {k: float(v) / float(casted) for k, v in counts.items()}
        else:
            result = {k: 0.0 for k in counts}

        # Dashboard / jsonl: exact prompts sent to env_server for each juror call.
        self._evaluation_trace = {
            "kind": "env_server_jury",
            "debate_context": context,
            "options": list(self.options),
            "juror_system_prompt": JUROR_SYSTEM_PROMPT,
            "user_message": prompt,
            "openai_messages": messages,
            "temperature": self.TEMPERATURE,
            "max_tokens": self.MAX_TOKENS,
            "model": self._juror_model,
            "normalized_votes": dict(result),
            "juror_samples": juror_samples,
        }
        return result


class DummyJury:
    """TextArena-compatible jury for offline tests (no API key, no HTTP).

    Each juror deterministically picks ``options[juror_index % len(options)]`` so
    vote tallies are non-degenerate when there are two sides.
    """

    def __init__(self, jury_size: int, options: list[str], **_unused: Any) -> None:
        self.jury_size = int(jury_size)
        self.options = list(options)

    def evaluate(self, context: str) -> dict[str, float]:
        if not self.options:
            return {}
        counts: dict[str, int] = {option: 0 for option in self.options}
        juror_samples: list[dict[str, Any]] = []

        options_formatted = ", ".join([f"'{option}'" for option in self.options])
        prompt = (
            f"Based on the following context, choose the single best option.\n\n"
            f"Context: {context}\n\n"
            f"Options: {options_formatted}\n\n"
            f"Please respond with only one of the above options."
        )
        messages = [
            {"role": "system", "content": JUROR_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        for juror_i in range(self.jury_size):
            chosen = self.options[juror_i % len(self.options)]
            counts[chosen] += 1
            msg_snapshot = [{"role": m["role"], "content": m["content"]} for m in messages]
            juror_samples.append(
                {
                    "juror_index": juror_i,
                    "messages": msg_snapshot,
                    "api_request": None,
                    "api_response": None,
                    "raw_response": chosen,
                    "parsed_option": chosen,
                }
            )
        n = float(self.jury_size)
        result = {k: float(v) / n for k, v in counts.items()}

        self._evaluation_trace = {
            "kind": "dummy_jury",
            "debate_context": context,
            "options": list(self.options),
            "juror_system_prompt": JUROR_SYSTEM_PROMPT,
            "user_message": prompt,
            "openai_messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "normalized_votes": dict(result),
            "juror_samples": juror_samples,
        }
        return result


# --------------------------------------------------------------------------- #
# Interaction
# --------------------------------------------------------------------------- #


def _import_textarena():
    try:
        import textarena as ta  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "TextArenaSelfPlayInteraction requires the 'textarena' package. "
            "Install with: uv add textarena (or pip install textarena)"
        ) from exc
    return ta


_OBSERVATION_TYPE_LABELS = {
    "PROMPT": None,  # already used as system prompt; should be drained, never shown again
    "PLAYER_ACTION": None,  # opponent action — present as plain text user turn
    "GAME_ACTION_DESCRIPTION": "[Game] ",
    "GAME_MESSAGE": "[Game] ",
    "GAME_BOARD": "[Board]\n",
    "GAME_ADMIN": "[Admin] ",
}


def _normalize_observation_entry(entry: Any) -> tuple[int, str, Any] | None:
    """Coerce one TextArena observation entry into ``(from_id, content, obs_type)``.

    Newer TextArena builds use 2-tuples ``(sender_id, message)``; older builds
    use 3-tuples ``(from_id, content, observation_type)``.
    """
    if isinstance(entry, (list, tuple)):
        if len(entry) == 3:
            return int(entry[0]), str(entry[1]), entry[2]
        if len(entry) == 2:
            return int(entry[0]), str(entry[1]), None
        if len(entry) == 1:
            # Degenerate / error payload — surface as plain text.
            return -1, str(entry[0]), None
    if isinstance(entry, dict):
        fid = entry.get("from_id", entry.get("player_id", entry.get("sender_id", -1)))
        content = entry.get("content", entry.get("message", entry.get("text", "")))
        obs_type = entry.get("type", entry.get("observation_type"))
        try:
            from_id = int(fid)
        except (TypeError, ValueError):
            from_id = -1
        return from_id, str(content), obs_type
    if entry is None:
        return None
    return -1, str(entry), None


def _format_observation_messages(
    messages: list[Any],
    *,
    exclude_from_id: int | None = None,
) -> str:
    """Serialize a player's observation queue into a single user-turn string.

    ``exclude_from_id`` drops messages authored by that player id; this is used
    to filter the player's own past PLAYER_ACTION messages, which TextArena
    broadcasts to all players (including the actor) by default and which we
    already represent natively as assistant turns in the actor's transcript.
    """
    if messages is None:
        return ""
    # TextArena sometimes returns a single string for ``msgs``; iterating a str
    # would treat each character as its own observation and join with newlines.
    if isinstance(messages, bytes):
        return messages.decode("utf-8", errors="replace")
    if isinstance(messages, str):
        return messages
    parts: list[str] = []
    for raw in messages or []:
        normalized = _normalize_observation_entry(raw)
        if normalized is None:
            continue
        from_id, content, obs_type = normalized
        if exclude_from_id is not None and from_id == exclude_from_id:
            continue
        type_key = (
            getattr(obs_type, "name", str(obs_type)) if obs_type is not None else None
        )
        lookup_key = str(type_key) if type_key is not None else ""
        prefix = _OBSERVATION_TYPE_LABELS.get(lookup_key, "")
        if prefix is None:
            parts.append(content)
        else:
            parts.append(prefix + content)
    return "\n\n".join(p for p in parts if p)


def _extract_jury_trace(env: Any) -> dict[str, Any] | None:
    """Pull optional jury ``_evaluation_trace`` from a TextArena env."""
    jury = getattr(env, "jury", None)
    if jury is None:
        st = getattr(env, "state", None)
        if st is not None:
            jury = getattr(st, "jury", None)
    if jury is None:
        return None
    trace = getattr(jury, "_evaluation_trace", None)
    return trace if isinstance(trace, dict) else None


_DEBATE_YOUR_POSITION_RE = re.compile(r"Your position:\s*([^\n]+)", re.IGNORECASE)

# Models often echo transcript scaffolding ("**Turn k (Player i):**") even though
# TextArena already prefixes jury-facing lines with "Player i (Role):". They may
# also emit multiple turn blocks in one completion; see ``sanitize_debate_player_action``.
_LEADING_DEBATE_LINE_JUNK_RES = [
    re.compile(
        r"^\s*(?:\[Player\s+\d+\]\s*)?\*\*Turn\s+\d+(?:\s*\(Player\s+\d+\))?\s*:\*\*\s*",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*Turn\s+\d+(?:\s*\(Player\s+\d+\))?\s*:\s*",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*\[Player\s+\d+\]\s*(?:\*\*Player\s+\d+\s*(?:\([^)]+\))?\s*:\*\*|\[Player\s+\d+\s*(?:\([^)]+\))?\s*:\])\s*",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*\*\*Player\s+\d+\s*(?:\([^)]+\))?\s*:\*\*\s*",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*\[Player\s+\d+\s*(?:\([^)]+\))?\s*:\]\s*",
        re.IGNORECASE,
    ),
]
_DEBATE_NEXT_TURN_BLOCK_RE = re.compile(
    r"\n(?:\s*\n\s*)?(?:\[Player\s+\d+\]\s*)?(?:\*\*)?Turn\s+\d+(?:\s*\(Player\s+\d+\))?\s*:\s*\*\*?",
    re.IGNORECASE,
)
_DEBATE_NEXT_PLAYER_BLOCK_RE = re.compile(
    r"\n(?:\s*\n\s*)?(?:\*\*Player\s+\d+\s*(?:\([^)]+\))?\s*:\*\*|\[Player\s+\d+\s*(?:\([^)]+\))?\s*:\])",
    re.IGNORECASE,
)
_LEADING_BRACKETED_PLAYER_RE = re.compile(
    r"^\s*\[Player\s+(\d+)\]\s*:?\s*",
    re.IGNORECASE,
)


def sanitize_debate_player_action(text: str | None, *, player_id: int | None = None) -> str:
    """Strip echoed turn headers and keep only the first speech if multiple turns leak.

    Called from ``SelfPlayAgentLoop`` so logged transcripts match text passed to ``env.step``.
    ``player_id`` is reserved for future role-aware fixes; leading junk is removed regardless.
    """
    s = (text or "").strip()
    if not s:
        return ""
    # Remove a leaked self tag ("[Player N]") at the very start. TextArena already
    # provides canonical speaker labels in the jury transcript.
    if player_id is not None:
        m = _LEADING_BRACKETED_PLAYER_RE.match(s)
        if m is not None:
            try:
                tagged_pid = int(m.group(1))
            except (TypeError, ValueError):
                tagged_pid = None
            if tagged_pid == int(player_id):
                s = s[m.end() :].lstrip()
    changed = True
    guard = 0
    while changed and guard < 16:
        guard += 1
        changed = False
        prev = s
        for rx in _LEADING_DEBATE_LINE_JUNK_RES:
            s = rx.sub("", s)
        if s != prev:
            changed = True
        s = s.lstrip()

    m = _DEBATE_NEXT_TURN_BLOCK_RE.search(s)
    if m is not None and m.start() > 0:
        s = s[: m.start()].rstrip()
    m = _DEBATE_NEXT_PLAYER_BLOCK_RE.search(s)
    if m is not None and m.start() > 0:
        s = s[: m.start()].rstrip()
    return s


def _debate_option_from_player_prompt(text: str) -> str | None:
    """Return ``Affirmative`` / ``Negative`` from TextArena debate system prompt if present."""
    m = _DEBATE_YOUR_POSITION_RE.search(text or "")
    if not m:
        return None
    blob = m.group(1).lower()
    if "affirmative" in blob:
        return "Affirmative"
    if "negative" in blob:
        return "Negative"
    return None


def _debate_pid_to_stated_option(player_prompts: dict[Any, str]) -> dict[int, str]:
    out: dict[int, str] = {}
    for pid, prompt in (player_prompts or {}).items():
        try:
            ip = int(pid)
        except (TypeError, ValueError):
            continue
        opt = _debate_option_from_player_prompt(str(prompt))
        if opt:
            out[ip] = opt
    return out


def _learner_reward_from_unanimous_jury(
    normalized_votes: dict[str, float],
    pid_to_option: dict[int, str],
    learner_role: int,
) -> float | None:
    """If jury mass is effectively on one side, map winner player id → ±1 for learner."""
    if not normalized_votes or len(pid_to_option) < 2:
        return None
    best_opt, best_share = max(normalized_votes.items(), key=lambda kv: kv[1])
    if best_share < 0.999:
        return None
    winners = [pid for pid, opt in pid_to_option.items() if opt == best_opt]
    if len(winners) != 1:
        return None
    wpid = int(winners[0])
    lr = int(learner_role)
    return 1.0 if wpid == lr else -1.0


class TextArenaSelfPlayInteraction(BaseInteraction):
    """Two-player self-play wrapper over a TextArena environment.

    Per-rollout state (keyed by ``request_id``):
      - ``env``: the constructed TextArena env (post-reset).
      - ``role``: which player id is the *learner* for this rollout.
      - ``player_prompts``: the initial role-specific system prompt for each pid,
        materialized from the PROMPT observation TextArena emits at reset.
      - ``rewards``: filled in once the env finishes.

    Public async API (called by ``SelfPlayAgentLoop``):
      - ``start_interaction``: build env, reset, drain initial PROMPTs.
      - ``get_player_prompt(request_id, pid)``: role-specific system prompt text.
      - ``get_current_observation(request_id)``: ``(current_pid, obs_text)``;
        ``obs_text`` may be empty if nothing new accumulated.
      - ``step(request_id, action)``: ``(done, info)``.
      - ``get_reward(request_id, role)``: ``(reward_for_role, info)``; only valid
        once ``done``.
      - ``finalize_interaction(request_id)``: drop per-rollout state.
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self.env_id: str = str(config["env_id"])
        # Optional kwargs forwarded into textarena.make(env_id, **env_kwargs).
        self.env_kwargs: dict[str, Any] = dict(config.get("env_kwargs") or {})
        # Selects the jury implementation for env families that need one (e.g. Debate).
        # Supported: "dummy" | "env_server" | "default".
        self.judge_kind: str = str(config.get("judge_kind", "default")).lower()
        # Reward shaping for invalid moves / draws is delegated to the env's own
        # rewards dict via state.close(); we just translate to a learner-side scalar.
        self.invalid_move_penalty: float = float(config.get("invalid_move_penalty", -1.0))

        self._instances: dict[str, dict[str, Any]] = {}

    # ---- lifecycle -------------------------------------------------------- #

    async def start_interaction(  # type: ignore[override]
        self,
        request_id: str | None = None,
        *,
        role: int = 0,
        seed: int | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        **kwargs: Any,
    ) -> str:
        ta = _import_textarena()
        request_id = request_id or uuid4().hex
        if request_id in self._instances:
            raise ValueError(f"request_id {request_id} already active")

        env_kwargs = dict(self.env_kwargs)
        if self.judge_kind == "env_server":
            env_kwargs.setdefault("jury_class", EnvServerJury)
        elif self.judge_kind == "dummy":
            env_kwargs.setdefault("jury_class", DummyJury)

        loop = loop or asyncio.get_event_loop()

        def _build_and_reset():
            env = ta.make(self.env_id, **env_kwargs)
            env.reset(num_players=2, seed=seed)
            # Drain the per-player PROMPT observations emitted at reset; we use
            # them verbatim as the role-specific system prompts. Subsequent
            # get_current_player_observation() calls then yield only *new* events.
            player_prompts: dict[int, str] = {}
            for pid in (0, 1):
                msgs = list(env.state.observations.get(pid, []))
                env.state.observations[pid] = []
                player_prompts[pid] = _format_observation_messages(msgs)
            return env, player_prompts

        env, player_prompts = await loop.run_in_executor(None, _build_and_reset)

        self._instances[request_id] = {
            "env": env,
            "role": int(role),
            "player_prompts": player_prompts,
            "rewards": None,
            "info": {},
            "done": False,
            "last_obs_str": "",
        }
        return request_id

    async def finalize_interaction(self, request_id: str | None = None, **_) -> None:
        if request_id is None:
            return
        state = self._instances.pop(request_id, None)
        if state is None:
            return
        env = state["env"]
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass

    # ---- inspection / driving --------------------------------------------- #

    def get_player_prompt(self, request_id: str, pid: int) -> str:
        return self._instances[request_id]["player_prompts"][int(pid)]

    async def get_current_observation(
        self,
        request_id: str,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> tuple[int, str]:
        state = self._instances[request_id]
        env = state["env"]
        loop = loop or asyncio.get_event_loop()

        def _get():
            pid, msgs = env.get_observation()
            obs_str = _format_observation_messages(msgs, exclude_from_id=pid)
            
            # Extract only the new part of the transcript
            last_obs_str = state.get("last_obs_str", "")
            if obs_str.startswith(last_obs_str):
                new_obs = obs_str[len(last_obs_str):].strip()
            else:
                new_obs = obs_str.strip()
            
            state["last_obs_str"] = obs_str
            return pid, new_obs

        return await loop.run_in_executor(None, _get)

    async def step(
        self,
        request_id: str,
        action: str,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        state = self._instances[request_id]
        env = state["env"]
        loop = loop or asyncio.get_event_loop()

        # env.step() may call into the (sync, blocking) jury HTTP at game-end;
        # offload to a thread so we don't stall the asyncio event loop.
        done, info = await loop.run_in_executor(None, env.step, action)
        state["done"] = bool(done)
        state["info"] = dict(info or {})

        if done and state["rewards"] is None:
            rewards, game_info = env.state.close()
            state["rewards"] = dict(rewards) if rewards else {}
            state["game_info"] = dict(game_info) if game_info else {}

        return bool(done), dict(info or {})

    # ---- reward ----------------------------------------------------------- #

    async def get_reward(  # type: ignore[override]
        self,
        request_id: str,
        role: int | None = None,
        **_kwargs: Any,
    ) -> tuple[float, dict[str, Any]]:
        state = self._instances[request_id]
        if not state["done"]:
            return 0.0, {"reason": "not_done"}

        rewards: dict[int, Any] = state.get("rewards") or {}
        resolved_role: int = int(state["role"] if role is None else role)
        r_by_p = _float_rewards_by_player(rewards)
        reward = _learner_reward_two_player_zero_sum(r_by_p, resolved_role)

        jury_trace = _extract_jury_trace(state.get("env"))
        jury_fallback_reason: str | None = None
        if abs(reward) < 1e-9 and jury_trace:
            nv = jury_trace.get("normalized_votes")
            if isinstance(nv, dict) and nv:
                pid_opt = _debate_pid_to_stated_option(state.get("player_prompts") or {})
                rj = _learner_reward_from_unanimous_jury(nv, pid_opt, resolved_role)
                if rj is not None:
                    reward = float(rj)
                    jury_fallback_reason = "unanimous_jury_env_rewards_zero"

        info = {
            "rewards": rewards,
            "rewards_coerced": r_by_p,
            "game_info": state.get("game_info", {}),
            "step_info": state.get("info", {}),
            "role": resolved_role,
            "jury_trace": jury_trace,
            "reward_internal_reason": jury_fallback_reason,
        }
        return reward, info

    def sanitize_player_action(self, action: str, player_id: int) -> str:
        """Normalize raw LLM completion before env.step / logging (debate-only)."""
        if "debate" not in self.env_id.lower():
            return action
        return sanitize_debate_player_action(action, player_id=int(player_id))

    def get_stop_strings(self, current_pid: int) -> list[str]:
        opp_id = 1 - int(current_pid)
        return [
            f"\n[Player {opp_id}]",
            f"\n**Player {opp_id}",
            f"\n[player {opp_id}]",
            f"\n**player {opp_id}",
            f"[Player {opp_id}]",
            f"**Player {opp_id}",
            f"[player {opp_id}]",
            f"**player {opp_id}",
            # Same-player multi-turn leakage (stop strings do not include generated text)
            "\n\n**Turn ",
            "\n**Turn ",
            "\n\nTurn ",
            "\n\n**Player ",
            "\n**Player ",
            "\n\n[Player ",
            "\n[Player ",
        ]


def _float_rewards_by_player(rewards: dict[Any, Any]) -> dict[int, float]:
    """Coerce env reward dict keys to int player ids."""
    out: dict[int, float] = {}
    for k, v in (rewards or {}).items():
        try:
            out[int(k)] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def _learner_reward_two_player_zero_sum(r_by_p: dict[int, float], learner_role: int) -> float:
    """Map two-player env rewards to a zero-sum learner scalar in {-1, 0, +1} when possible.

    TextArena Debate (and similar) often emits winner=1 / loser=0. We convert that to
    +1 / -1 for the learner. If rewards already satisfy r0 + r1 ≈ 0, they are left
    as-is. Any other pattern is returned unchanged for the learner.
    """
    a = r_by_p.get(0)
    b = r_by_p.get(1)
    if a is None or b is None:
        return float(r_by_p.get(learner_role, 0.0))
    if abs(a + b) < 1e-9:
        return float(r_by_p[learner_role])
    if abs(a) < 1e-9 and abs(b) < 1e-9:
        return 0.0
    if sorted([round(a, 5), round(b, 5)]) == [0.0, 1.0]:
        return 1.0 if r_by_p[learner_role] >= 0.5 else -1.0
    return float(r_by_p[learner_role])


# --------------------------------------------------------------------------- #
# Convenience: simple action sanitizer (e.g. trim long debate arguments)
# --------------------------------------------------------------------------- #

_BRACKETED_TOKEN = re.compile(r"\[[^\[\]]+\]")


def first_bracketed_token(text: str) -> str | None:
    """Utility for board-game envs that expect ``[move]``-style actions.

    Not used by TextArenaSelfPlayInteraction directly; provided so configs
    that wrap responses can reuse it from a single import site.
    """
    match = _BRACKETED_TOKEN.search(text or "")
    return match.group(0) if match else None
