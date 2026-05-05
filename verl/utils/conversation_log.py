# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Append-only JSONL logging for rollout / interaction transcripts.

Each line is a JSON object. Self-play debate ``full_conversation`` rows (see
``log_schema_version`` in the payload) store raw policy and jury API payloads,
``trainer_step`` (PPO ``global_steps``), and related fields;
UIs should summarize rather than treating ``prompt`` / ``debate_public_transcript``
as the only source of truth.

Top-level ``timestamp`` is UTC RFC 3339 with a ``Z`` suffix; ``timestamp_unix`` is
``time.time()`` seconds (float) for stable sorting and correlation with other tools.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import UTC, datetime

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "DEBUG"))


def _utc_rfc3339_z(*, timespec: str = "microseconds") -> str:
    """UTC wall time as RFC 3339 with ``Z`` (e.g. ``2026-05-05T13:40:16.641724Z``)."""
    return datetime.now(UTC).isoformat(timespec=timespec).replace("+00:00", "Z")


def append_log_entry(
    conversation_log_path: str,
    item_id: str,
    request_id: str,
    source: str,
    event_type: str,
    payload: dict,
) -> None:
    if not conversation_log_path:
        return
    entry = {
        "timestamp": _utc_rfc3339_z(),
        "timestamp_unix": time.time(),
        "item_id": item_id,
        "request_id": request_id,
        "source": source,
        "event_type": event_type,
        **payload,
    }
    line = json.dumps(entry, ensure_ascii=False, default=str) + "\n"
    try:
        with open(conversation_log_path, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        logger.exception("Failed to append conversation log to %s", conversation_log_path)
