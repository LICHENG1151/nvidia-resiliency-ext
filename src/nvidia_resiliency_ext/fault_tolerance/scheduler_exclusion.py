# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Consume Scheduler Exclusion decisions before joining rendezvous."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Mapping, Optional

from nvidia_resiliency_ext.shared_utils.job_metadata import (
    slurm_array_job_id_from_env,
    slurm_array_task_id_from_env,
    slurm_restart_count_from_env,
)
from nvidia_resiliency_ext.shared_utils.log_manager import LogConfig

log = logging.getLogger(LogConfig.name)

_DECISION_SCHEMA_VERSION = 1
_INITIAL_DECISION_READ_BYTES = 8 * 1024
_MAX_DECISION_LINE_BYTES = 1024 * 1024


@dataclass(frozen=True)
class SlurmArrayTaskGeneration:
    """Identity of one allocation generation of a Slurm array task."""

    job_id: str
    task_id: str
    restart_count: int

    @property
    def replacement_group_id(self) -> str:
        """Return the opaque rendezvous replacement-group token."""
        return f"{self.task_id}:{self.restart_count}"


def current_slurm_array_task_generation(
    env: Optional[Mapping[str, str]] = None,
) -> Optional[SlurmArrayTaskGeneration]:
    """Return the current Slurm array-task generation, if applicable."""
    environ = os.environ if env is None else env
    job_id = slurm_array_job_id_from_env(environ)
    task_id = slurm_array_task_id_from_env(environ)
    if not job_id or not task_id:
        return None

    return SlurmArrayTaskGeneration(job_id, task_id, slurm_restart_count_from_env(environ))


def current_slurm_array_replacement_group_id(
    env: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Return a generation-aware replacement-group token for a Slurm array task."""
    environ = os.environ if env is None else env
    task_id = slurm_array_task_id_from_env(environ)
    if not task_id:
        return None
    return f"{task_id}:{slurm_restart_count_from_env(environ)}"


def is_current_array_task_node0(env: Optional[Mapping[str, str]] = None) -> bool:
    """Return whether this launcher is Node0 of its Slurm array task."""
    environ = os.environ if env is None else env
    if slurm_array_task_id_from_env(environ) is None:
        return False

    node_id = environ.get("SLURM_NODEID")
    if node_id is not None:
        return node_id.strip() == "0"

    process_id = environ.get("SLURM_PROCID")
    return process_id is not None and process_id.strip() == "0"


def excluded_current_array_task(
    directory: str,
    *,
    env: Optional[Mapping[str, str]] = None,
    now: Optional[float] = None,
    round_id: Optional[int] = None,
) -> Optional[SlurmArrayTaskGeneration]:
    """Return the current excluded generation, failing open on artifact errors."""
    environ = os.environ if env is None else env
    if not is_current_array_task_node0(environ):
        return None

    check_started = time.monotonic()
    generation: Optional[SlurmArrayTaskGeneration] = None
    outcome = "not_applicable"
    try:
        generation = current_slurm_array_task_generation(environ)
        if generation is None:
            return None
        decision_path = _decision_file_path(directory, generation.job_id)
        decision = _read_first_decision(decision_path)
        matched_generation, outcome = _match_generation(
            decision,
            generation,
            time.time() if now is None else now,
        )
        return matched_generation
    except FileNotFoundError:
        outcome = "missing"
        log.debug("Scheduler Exclusion decision is not available in %s", directory)
    except OSError as exc:
        outcome = "io_error"
        log.warning("Ignoring Scheduler Exclusion decision: %s", exc)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        outcome = "invalid"
        log.warning("Ignoring Scheduler Exclusion decision: %s", exc)
    finally:
        elapsed_ms = (time.monotonic() - check_started) * 1000.0
        log.info(
            "Scheduler Exclusion FT check job_id=%s round=%s task_id=%s restart_count=%s "
            "outcome=%s elapsed_ms=%.3f",
            generation.job_id if generation is not None else "unknown",
            round_id if round_id is not None else "unknown",
            generation.task_id if generation is not None else "unknown",
            generation.restart_count if generation is not None else "unknown",
            outcome,
            elapsed_ms,
        )
    return None


def _decision_file_path(directory: str, job_id: str) -> Path:
    base = Path(directory)
    if not base.is_absolute():
        raise ValueError(f"scheduler exclusion directory must be absolute: {directory!r}")
    if Path(job_id).name != job_id:
        raise ValueError(f"invalid Slurm array job ID: {job_id!r}")
    return base / f"scheduler_exclusion.{job_id}.jsonl"


def _read_first_decision(path: Path) -> object:
    descriptor = os.open(path, os.O_RDONLY)
    data = bytearray()
    read_size = _INITIAL_DECISION_READ_BYTES
    try:
        while len(data) <= _MAX_DECISION_LINE_BYTES:
            remaining = _MAX_DECISION_LINE_BYTES + 1 - len(data)
            chunk = os.read(descriptor, min(read_size, remaining))
            if not chunk:
                break

            newline = chunk.find(b"\n")
            if newline >= 0:
                data.extend(chunk[:newline])
                return json.loads(data)

            data.extend(chunk)
            read_size = _MAX_DECISION_LINE_BYTES + 1 - len(data)
    finally:
        os.close(descriptor)

    if len(data) > _MAX_DECISION_LINE_BYTES:
        raise ValueError(f"first decision record exceeds {_MAX_DECISION_LINE_BYTES} bytes: {path}")
    raise ValueError(f"first decision record is not newline terminated: {path}")


def _match_generation(
    decision: object,
    generation: SlurmArrayTaskGeneration,
    now: float,
) -> tuple[Optional[SlurmArrayTaskGeneration], str]:
    if not isinstance(decision, dict):
        raise ValueError("first Scheduler Exclusion record must be a JSON object")
    if decision.get("type") != "decision":
        raise ValueError("first Scheduler Exclusion record must have type='decision'")
    if decision.get("schema_version") != _DECISION_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported Scheduler Exclusion schema version: {decision.get('schema_version')!r}"
        )
    if decision.get("scope") != "array_task":
        raise ValueError("first Scheduler Exclusion record must have scope='array_task'")
    if decision.get("job_id") != generation.job_id:
        raise ValueError(
            "Scheduler Exclusion job ID does not match this Slurm array job: "
            f"{decision.get('job_id')!r} != {generation.job_id!r}"
        )

    excluded_tasks = decision.get("excluded_array_tasks")
    if not isinstance(excluded_tasks, list):
        raise ValueError("excluded_array_tasks must be a list")

    matched_expiry: Optional[float] = None
    for entry in excluded_tasks:
        if not isinstance(entry, dict):
            raise ValueError("excluded_array_tasks entries must be JSON objects")
        task_id = entry.get("task_id")
        restart_count = entry.get("restart_count")
        valid_until = entry.get("valid_until")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("excluded task_id must be a non-empty string")
        if isinstance(restart_count, bool) or not isinstance(restart_count, int):
            raise ValueError("excluded restart_count must be an integer")
        if task_id == generation.task_id and restart_count == generation.restart_count:
            expiry = _parse_timestamp(valid_until)
            if matched_expiry is None or expiry > matched_expiry:
                matched_expiry = expiry

    if matched_expiry is not None and matched_expiry > now:
        return generation, "excluded"
    if matched_expiry is not None:
        return None, "expired"
    return None, "not_excluded"


def _parse_timestamp(value: object) -> float:
    if not isinstance(value, str) or not value:
        raise ValueError("valid_until must be an RFC 3339 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"invalid valid_until timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"valid_until timestamp must include a timezone: {value!r}")
    return parsed.timestamp()
