"""Self-play agent loop driving two-player TextArena environments.

For each rollout:
  1. Reset the env (deterministic per ``seed``) and pick a *learner role* from
     the dataset row (``extra_info.role`` ∈ {0, 1}).
  2. Drive the learner with the live training-policy LLM. The opponent uses the
     same servers as the learner unless a separate policy is configured via
     ``actor_rollout_ref.rollout.agent.opponent_checkpoint_path`` (fixed) or
     ``opponent_policy_lag_global_steps`` (loads
     ``{default_local_dir}/global_step_{step-lag}/actor/huggingface`` and refreshes
     during training when using vLLM rollout).
  3. Maintain two independent token buffers, but only the *learner's* buffer is exported as
     the trajectory (response_mask=1 on learner-generated tokens, =0 elsewhere).
  4. On termination, query the interaction for a scalar reward keyed on the
     learner role.

Without ``opponent_checkpoint_path`` or ``opponent_policy_lag_global_steps``, both sides use the live policy
(classic self-play). With either option, only the learner is on-policy for PPO; the opponent is frozen
between refreshes (lag mode reloads from saved actor checkpoints).

This emits one trajectory per game; pair dataset rows by duplicating each topic into two rows
(role=0, role=1) with distinct ``extra_info.index`` so GRPO groups rollouts by ``(topic, role)``.

**Full-conversation JSONL** (when ``interaction.full_conversation_log_path`` is
set and ``log_p_full_conversation`` sets the fraction of **dataset rows** logged): a single
``event_type=full_conversation`` record holds *raw* training data for dashboards
and offline analysis.

**Which rows log:** ``stride = ceil(1/p)``. When a topic seed is available,
we log rows where ``topic_seed % stride == 0`` (seeds 0, stride, 2·stride, …),
which ensures both debate roles for that seed are logged. If no seed is present,
we fall back to ``dataset_index % stride == 0``. Only ``rollout_n == 0`` (the first
of ``rollout.n`` samples) is eligible.

``trainer_step`` / ``training_epoch`` in the payload are for analysis; row choice is
seed/index-based, not PPO step-based.
``turn_traces`` lists every ``generate`` call with the full
chat message list, the rendered chat-template string sent to the engine, token
counts, sampling params, decoded output, and output token ids. ``jury_trace`` is
filled by :mod:`verl.interactions.textarena_self_play` with per-juror ``messages``,
``api_request``, and ``api_response`` (see ``log_schema_version``).
"""

from __future__ import annotations

import json
import logging
import math
import os
from typing import Any, Optional, cast
from uuid import uuid4

from omegaconf import OmegaConf

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopMetrics,
    AgentLoopOutput,
    AsyncLLMServerManager,
)
from verl.interactions.utils.interaction_registry import get_interaction_class
from verl.utils.conversation_log import append_log_entry
from verl.utils.profiler import simple_timer

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _json_safe_copy(obj: Any) -> Any:
    """Round-trip for JSONL logging (handles sets, etc.)."""
    try:
        return json.loads(json.dumps(obj, default=str))
    except (TypeError, ValueError):
        return str(obj)


def _initialize_interaction(interaction_cfg: dict[str, Any]):
    cls_name = interaction_cfg["class_name"]
    cls = get_interaction_class(cls_name)
    cfg = {k: v for k, v in interaction_cfg.items() if k not in {"name", "class_name"}}
    return cls(config=cfg)


class SelfPlayAgentLoop(AgentLoopBase):
    """Two-player self-play loop: learner uses the live training policy; opponent may use a fixed checkpoint."""

    def __init__(
        self,
        trainer_config,
        server_manager,
        tokenizer,
        processor,
        opponent_server_manager: Optional[AsyncLLMServerManager] = None,
        **kwargs,
    ):
        super().__init__(trainer_config, server_manager, tokenizer, processor, **kwargs)
        self.opponent_server_manager = opponent_server_manager or server_manager

        multi_turn = self.config.actor_rollout_ref.rollout.multi_turn
        interaction_cfg = cast(
            "dict[str, Any]",
            OmegaConf.to_container(multi_turn["interaction"], resolve=True),
        )
        # Pull self-play loop knobs out of the interaction config so we don't
        # need to extend the project's structured ``MultiTurnConfig`` dataclass.
        # Unknown keys passed through to the interaction class are ignored.
        raw_action_max_tokens = interaction_cfg.pop("action_max_tokens", None)
        self.action_max_tokens = None if raw_action_max_tokens is None else int(raw_action_max_tokens)
        if self.action_max_tokens is not None and self.action_max_tokens < 1:
            raise ValueError("interaction.action_max_tokens must be >= 1 when provided.")

        full_log = interaction_cfg.pop("full_conversation_log_path", None)
        self.full_conversation_log_path = (str(full_log).strip() if full_log else "") or ""
        self.log_p_full_conversation = float(interaction_cfg.pop("log_p_full_conversation", 0.0) or 0.0)
        if not 0.0 <= self.log_p_full_conversation <= 1.0:
            raise ValueError("interaction.log_p_full_conversation must be between 0.0 and 1.0.")
        # log_p_full_conversation -> stride = ceil(1/p). Prefer selecting by topic_seed % stride == 0
        # when available (stable across dataset layouts), else dataset_index % stride == 0. First
        # rollout only.
        if self.log_p_full_conversation > 0:
            self._log_full_conversation_stride = max(1, math.ceil(1.0 / self.log_p_full_conversation))
        else:
            self._log_full_conversation_stride = 0
        for path in (self.full_conversation_log_path,):
            if path:
                os.makedirs(os.path.dirname(path), exist_ok=True)

        self.interaction = _initialize_interaction(interaction_cfg)

        self.apply_chat_template_kwargs = self.config.data.get("apply_chat_template_kwargs", {})
        # max_assistant_turns caps how many times the *learner* may generate.
        # Opponent moves still run until the env reports ``done`` (loop only
        # stops when it would be the learner's turn again past the cap).
        self.max_assistant_turns = int(multi_turn["max_assistant_turns"])

        rollout_cfg = self.config.actor_rollout_ref.rollout
        self.max_context_tokens = int(rollout_cfg.prompt_length) + int(rollout_cfg.response_length)
        self.max_prompt_length = int(self.config.data.max_prompt_length)
        self.max_response_length = int(self.config.data.max_response_length)

    async def _chat_template_prompt_text(self, messages: list[dict[str, str]]) -> str | None:
        """Full string passed to the inference engine (roles + chat template + gen prompt)."""

        def _render() -> str:
            return self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                **self.apply_chat_template_kwargs,
            )

        try:
            return await self.loop.run_in_executor(None, _render)
        except Exception:
            logger.exception("[SelfPlayAgentLoop] apply_chat_template(tokenize=False) failed")
            return None

    # ------------------------------------------------------------------ utils

    async def _tokenize_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool,
    ) -> list[int]:
        return await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=add_generation_prompt,
                tokenize=True,
                **self.apply_chat_template_kwargs,
            ),
        )

    def _resolve_max_tokens(self, sampling_params: dict[str, Any], remaining: int) -> int | None:
        """Bound generation length by remaining context, action cap, and base sampling cap."""
        candidates = [remaining]
        if self.action_max_tokens is not None:
            candidates.append(self.action_max_tokens)
        base = sampling_params.get("max_tokens")
        if base is not None:
            candidates.append(int(base))
        return min(candidates) if candidates else None

    # ------------------------------------------------------------------- main

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        request_id = uuid4().hex
        item_id = kwargs.get("item_id", request_id)
        extra_info = dict(kwargs.get("extra_info") or {})
        role = int(extra_info.get("role", 0))
        seed = extra_info.get("seed")
        if seed is not None:
            seed = int(seed)

        agent_metrics: dict[str, float] = {"terminated_due_to_length": 0.0}

        ground_truth = kwargs.get("ground_truth")
        _raw_gs = kwargs.get("global_step")
        if _raw_gs is None:
            _raw_gs = extra_info.get("global_step")
        try:
            global_step = int(_raw_gs) if _raw_gs is not None else -1
        except (TypeError, ValueError):
            global_step = -1

        _raw_te = kwargs.get("training_epoch")
        if _raw_te is None:
            _raw_te = extra_info.get("training_epoch")
        try:
            training_epoch = int(_raw_te) if _raw_te is not None else None
        except (TypeError, ValueError):
            training_epoch = None

        idx_raw = kwargs.get("index", extra_info.get("index", 0))
        try:
            dataset_index = int(idx_raw)  # parquet row index (0..N-1); GRPO grouping index in batch
        except (TypeError, ValueError):
            dataset_index = 0
        rn_raw = kwargs.get("rollout_n", 0)
        try:
            rollout_n = int(rn_raw)
        except (TypeError, ValueError):
            rollout_n = 0

        seed_raw = extra_info.get("seed")
        topic_seed_payload: int | None
        try:
            topic_seed_payload = int(seed_raw) if seed_raw is not None else None
        except (TypeError, ValueError):
            topic_seed_payload = None

        # Prefer selecting by the underlying topic seed when available so debate logs
        # are stable across dataset layouts (e.g., two rows per seed for role=0/1).
        # Fallback to dataset_index when seed is missing.
        log_selection_key_kind = "dataset_index"
        log_selection_key = dataset_index
        if topic_seed_payload is not None:
            log_selection_key_kind = "topic_seed"
            log_selection_key = topic_seed_payload

        log_this_full = bool(
            self.full_conversation_log_path
            and self._log_full_conversation_stride > 0
            and (log_selection_key % self._log_full_conversation_stride == 0)
            and (rollout_n == 0)
        )
        chronological_turns: list[dict[str, str]] = []
        turn_traces: list[dict[str, Any]] = []
        debate_public_lines: list[dict[str, Any]] = []
        dialogue_turn_seq = 0

        with simple_timer("total", agent_metrics):
            # ----- env / interaction setup
            with simple_timer("start_interaction", agent_metrics):
                await self.interaction.start_interaction(
                    request_id=request_id,
                    role=role,
                    seed=seed,
                    loop=self.loop,
                )

            learner_prompt = self.interaction.get_player_prompt(request_id, role)
            opp_prompt = self.interaction.get_player_prompt(request_id, 1 - role)

            learner_messages: list[dict[str, str]] = [{"role": "system", "content": learner_prompt}]
            opp_messages: list[dict[str, str]] = [{"role": "system", "content": opp_prompt}]

            learner_ids = await self._tokenize_messages(learner_messages, add_generation_prompt=True)
            opp_ids = await self._tokenize_messages(opp_messages, add_generation_prompt=True)

            learner_mask: list[int] = [0] * len(learner_ids)
            prompt_len = len(learner_ids)
            agent_metrics["initial_prompt_length"] = float(prompt_len)
            if prompt_len > self.max_prompt_length:
                logger.warning(
                    "[SelfPlayAgentLoop][%s] system prompt length %d exceeds data.max_prompt_length=%d",
                    item_id,
                    prompt_len,
                    self.max_prompt_length,
                )

            # ----- play
            done = False
            learner_turns = 0
            num_total_turns = 0
            terminated_due_to_length = False

            while not done:
                current_pid, observation = await self.interaction.get_current_observation(
                    request_id, loop=self.loop
                )
                is_learner = current_pid == role
                if is_learner and learner_turns >= self.max_assistant_turns:
                    break
                turn_messages: list[dict[str, str]] = []
                if observation:
                    turn_messages.append({"role": "user", "content": observation})
                    chronological_turns.append(
                        # Observation text may already carry speaker identity from the env
                        # (e.g., "[Player 0] ..."). Do not prepend the current receiver id,
                        # which creates misleading duplicates like "[player 1] [Player 0] ...".
                        {"role": "user", "content": observation}
                    )

                # Append the (optional) observation as a user turn to the active
                # buffer, with add_generation_prompt=True so the next generate()
                # call begins immediately at the assistant header.
                if is_learner:
                    if turn_messages:
                        obs_ids = await self._tokenize_messages(
                            turn_messages, add_generation_prompt=True
                        )
                        learner_ids.extend(obs_ids)
                        learner_mask.extend([0] * len(obs_ids))
                        learner_messages.extend(turn_messages)
                    target_ids = learner_ids
                    pre_action_messages = list(learner_messages)
                else:
                    if turn_messages:
                        obs_ids = await self._tokenize_messages(
                            turn_messages, add_generation_prompt=True
                        )
                        opp_ids.extend(obs_ids)
                        opp_messages.extend(turn_messages)
                    target_ids = opp_ids
                    pre_action_messages = list(opp_messages)

                remaining = self.max_context_tokens - len(target_ids)
                if remaining < 1:
                    terminated_due_to_length = True
                    logger.warning(
                        "[SelfPlayAgentLoop][%s] Stopping before generate: player %s context is "
                        "%d tokens but max_context_tokens=%d (rollout prompt_length+response_length). "
                        "Raise those (and rollout max_model_len / data.max_* ) for multi-turn debate.",
                        item_id,
                        current_pid,
                        len(target_ids),
                        self.max_context_tokens,
                    )
                    break

                turn_sampling = dict(sampling_params)
                resolved_max = self._resolve_max_tokens(sampling_params, remaining)
                if resolved_max is not None:
                    turn_sampling["max_tokens"] = resolved_max
                
                if hasattr(self.interaction, "get_stop_strings"):
                    existing_stop = turn_sampling.get("stop", [])
                    if isinstance(existing_stop, str):
                        existing_stop = [existing_stop]
                    stop_strings = self.interaction.get_stop_strings(current_pid)
                    turn_sampling["stop"] = list(set(existing_stop + stop_strings))

                with simple_timer("generate_sequences", agent_metrics):
                    gen_client = self.server_manager if is_learner else self.opponent_server_manager
                    output = await gen_client.generate(
                        request_id=request_id,
                        prompt_ids=target_ids,
                        sampling_params=turn_sampling,
                    )

                gen_ids = list(output.token_ids)
                if is_learner:
                    learner_ids.extend(gen_ids)
                    learner_mask.extend([1] * len(gen_ids))
                    learner_turns += 1
                else:
                    opp_ids.extend(gen_ids)

                action_text_raw = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                action_text = action_text_raw
                sanitizer = getattr(self.interaction, "sanitize_player_action", None)
                if callable(sanitizer):
                    action_text = sanitizer(action_text, int(current_pid))
                chronological_turns.append(
                    {"role": "assistant", "content": f"[player {current_pid}] {action_text}"}
                )

                if is_learner:
                    # Keep logged history aligned with model output tokens actually generated.
                    learner_messages.append({"role": "assistant", "content": action_text_raw})
                else:
                    opp_messages.append({"role": "assistant", "content": action_text_raw})

                model_chat_template_prompt = await self._chat_template_prompt_text(pre_action_messages)
                turn_traces.append(
                    {
                        "dialogue_turn_index": dialogue_turn_seq,
                        "player_id": int(current_pid),
                        "is_learner_move": bool(is_learner),
                        "model_input_messages": [dict(m) for m in pre_action_messages],
                        "model_chat_template_prompt": model_chat_template_prompt,
                        "model_input_token_count": int(len(target_ids)),
                        "sampling_params": _json_safe_copy(turn_sampling),
                        "model_output_text": action_text_raw,
                        "model_output_token_ids": list(gen_ids),
                    }
                )
                debate_public_lines.append(
                    {
                        "speaker": f"Agent {int(current_pid) + 1}",
                        "player_id": int(current_pid),
                        "text": action_text,
                    }
                )
                dialogue_turn_seq += 1

                num_total_turns += 1

                # The opponent picks up this action via get_current_observation
                # on the *next* loop iteration: TextArena broadcasts
                # PLAYER_ACTION to both queues with from_id=actor, and the
                # interaction filters own-id messages out of each side's view.

                # ``tool_calls`` is the metric key verl's performance
                # aggregator (``_performance_metrics``) reads; we reuse it for
                # env-step latency so existing dashboards keep working.
                with simple_timer("tool_calls", agent_metrics):
                    done, _info = await self.interaction.step(
                        request_id, action_text, loop=self.loop
                    )

            # ----- reward
            with simple_timer("get_reward", agent_metrics):
                reward, reward_info = await self.interaction.get_reward(
                    request_id=request_id, role=role
                )

            await self.interaction.finalize_interaction(request_id=request_id)

            # ----- pack output
            response_ids = learner_ids[prompt_len:]
            response_mask = learner_mask[prompt_len:]
            prompt_ids_out = learner_ids[:prompt_len]

            if len(response_ids) > self.max_response_length:
                response_ids = response_ids[: self.max_response_length]
                response_mask = response_mask[: self.max_response_length]
                # Per project convention: budget overflow zeroes the reward
                # so we don't reinforce truncated trajectories.
                reward = 0.0

            # Zero out special tokens in the response mask (avoid training the
            # eos/pad as a generated token).
            special_token_ids = set(self.tokenizer.all_special_ids)
            for i, tok in enumerate(response_ids):
                if tok in special_token_ids:
                    response_mask[i] = 0

            agent_metrics["terminated_due_to_length"] = float(terminated_due_to_length)
            agent_metrics["learner_turns"] = float(learner_turns)
            agent_metrics["total_turns"] = float(num_total_turns)
            agent_metrics["reward"] = float(reward)
            if isinstance(reward_info, dict):
                rewards_dict = reward_info.get("rewards") or {}
                agent_metrics["learner_won"] = float(reward > 0)
                agent_metrics["learner_lost"] = float(reward < 0)
                agent_metrics["draw"] = float(reward == 0 and bool(rewards_dict))

            jury_trace = reward_info.get("jury_trace") if isinstance(reward_info, dict) else None
            debate_transcript_logged: list[dict[str, Any]] = list(debate_public_lines)
            if isinstance(jury_trace, dict) and jury_trace:
                vs = ", ".join(
                    f"{k}={float(v):.3f}"
                    for k, v in sorted((jury_trace.get("normalized_votes") or {}).items())
                )
                debate_transcript_logged.append(
                    {
                        "speaker": "Judge",
                        "player_id": -1,
                        "text": vs or "(see jury_trace)",
                    }
                )

            if log_this_full:
                ri_reason = reward_info.get("reason") if isinstance(reward_info, dict) else None
                ri_extra = (
                    reward_info.get("reward_internal_reason") if isinstance(reward_info, dict) else None
                )
                reward_reason = ri_reason or ri_extra
                episode_incomplete = ri_reason == "not_done"
                judge_kind = getattr(self.interaction, "judge_kind", None)
                # Raw training transcript for tools like scripts/log_dashboard_streamlit.py;
                # ``debate_public_transcript`` / ``prompt`` are summary views only.
                append_log_entry(
                    conversation_log_path=self.full_conversation_log_path,
                    item_id=str(item_id),
                    request_id=request_id,
                    source="self_play",
                    event_type="full_conversation",
                    payload={
                        "log_schema_version": 2,
                        "ground_truth": ground_truth,
                        "global_step": global_step,
                        "trainer_step": global_step,
                        "training_epoch": training_epoch,
                        "dataset_index": dataset_index,
                        "topic_seed": topic_seed_payload,
                        "log_selection_key": log_selection_key,
                        "log_selection_key_kind": log_selection_key_kind,
                        "log_full_conversation_stride": self._log_full_conversation_stride,
                        "rollout_n_logged": rollout_n,
                        "prompt": chronological_turns,
                        "response": "",
                        "num_questions": num_total_turns,
                        "reward_score": float(reward),
                        "len_conversation": len(chronological_turns),
                        "num_user_turns": sum(1 for m in chronological_turns if m.get("role") == "user"),
                        "num_assistant_turns": sum(
                            1 for m in chronological_turns if m.get("role") == "assistant"
                        ),
                        "response_length": len(response_ids),
                        "self_play_role": role,
                        "debate_public_transcript": debate_transcript_logged,
                        "turn_traces": turn_traces,
                        "jury_trace": jury_trace,
                        "episode_incomplete": episode_incomplete,
                        "reward_internal_reason": reward_reason,
                        "judge_kind": judge_kind,
                    },
                )

            return AgentLoopOutput(
                prompt_ids=prompt_ids_out,
                response_ids=response_ids,
                response_mask=response_mask,
                reward_score=float(reward),
                num_turns=learner_turns,
                metrics=cast(AgentLoopMetrics, agent_metrics),
                extra_fields={
                    "self_play_role": role,
                    "self_play_reward_info": reward_info if isinstance(reward_info, dict) else {},
                },
            )
