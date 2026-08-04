# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from unittest.mock import patch

import pytest

from nvidia_resiliency_ext.fault_tolerance.scheduler_exclusion import (
    SlurmArrayTaskGeneration,
    current_slurm_array_replacement_group_id,
    current_slurm_array_task_generation,
    excluded_current_array_task,
    is_current_array_task_node0,
)


def _environment(**overrides):
    values = {
        "SLURM_ARRAY_JOB_ID": "123",
        "SLURM_ARRAY_TASK_ID": "7",
        "SLURM_RESTART_COUNT": "2",
        "SLURM_NODEID": "0",
        "SLURM_PROCID": "0",
    }
    values.update(overrides)
    return values


def _write_decision(tmp_path, *, job_id="123", entries=None, schema_version=1):
    if entries is None:
        entries = [
            {
                "task_id": "7",
                "restart_count": 2,
                "valid_until": "2026-08-05T12:30:00Z",
            }
        ]
    decision = {
        "type": "decision",
        "schema_version": schema_version,
        "job_id": job_id,
        "generated_at": "2026-08-05T12:00:00Z",
        "scope": "array_task",
        "excluded_array_tasks": entries,
    }
    path = tmp_path / "scheduler_exclusion.123.jsonl"
    path.write_text(json.dumps(decision) + "\n", encoding="utf-8")
    return path


def _timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def _scheduler_check_message(caplog):
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("Scheduler Exclusion FT check ")
    ]
    assert len(messages) == 1
    return messages[0]


def test_current_generation_and_replacement_group_are_restart_aware():
    env = _environment()

    assert current_slurm_array_task_generation(env) == SlurmArrayTaskGeneration("123", "7", 2)
    assert current_slurm_array_replacement_group_id(env) == "7:2"
    assert current_slurm_array_replacement_group_id({"SLURM_ARRAY_TASK_ID": "7"}) == "7:0"


@pytest.mark.parametrize("value", ["invalid", "-1"])
def test_current_generation_rejects_invalid_restart_count(value):
    with pytest.raises(ValueError, match="SLURM_RESTART_COUNT"):
        current_slurm_array_task_generation(_environment(SLURM_RESTART_COUNT=value))


def test_node0_prefers_node_id_and_supports_process_id_fallback():
    assert is_current_array_task_node0(_environment())
    assert not is_current_array_task_node0(_environment(SLURM_NODEID="1", SLURM_PROCID="0"))

    env = _environment()
    del env["SLURM_NODEID"]
    assert is_current_array_task_node0(env)
    env["SLURM_PROCID"] = "1"
    assert not is_current_array_task_node0(env)


def test_matching_unexpired_generation_is_excluded(tmp_path, caplog):
    _write_decision(tmp_path)

    with (
        caplog.at_level(logging.INFO),
        patch(
            "nvidia_resiliency_ext.fault_tolerance.scheduler_exclusion.time.monotonic",
            side_effect=[100.0, 100.00125],
        ),
    ):
        assert excluded_current_array_task(
            str(tmp_path),
            env=_environment(),
            now=_timestamp("2026-08-05T12:15:00Z"),
            round_id=4,
        ) == SlurmArrayTaskGeneration("123", "7", 2)

    message = _scheduler_check_message(caplog)
    assert "job_id=123 round=4 task_id=7 restart_count=2" in message
    assert "outcome=excluded" in message
    assert "elapsed_ms=1.250" in message


def test_short_decision_uses_only_the_initial_read(tmp_path):
    path = _write_decision(tmp_path)
    with path.open("ab") as stream:
        stream.write(b"x" * (128 * 1024))

    real_read = os.read
    read_sizes = []

    def recording_read(descriptor, size):
        read_sizes.append(size)
        return real_read(descriptor, size)

    with patch(
        "nvidia_resiliency_ext.fault_tolerance.scheduler_exclusion.os.read",
        side_effect=recording_read,
    ):
        assert excluded_current_array_task(
            str(tmp_path),
            env=_environment(),
            now=_timestamp("2026-08-05T12:15:00Z"),
        ) == SlurmArrayTaskGeneration("123", "7", 2)

    assert read_sizes == [8 * 1024]


def test_large_decision_uses_continuation_reads(tmp_path):
    entries = [
        {
            "task_id": str(task_id),
            "restart_count": 2,
            "valid_until": "2026-08-05T12:30:00Z",
        }
        for task_id in range(1000)
    ]
    entries.append(
        {
            "task_id": "7",
            "restart_count": 2,
            "valid_until": "2026-08-05T12:30:00Z",
        }
    )
    _write_decision(tmp_path, entries=entries)

    real_read = os.read
    read_sizes = []

    def recording_read(descriptor, size):
        read_sizes.append(size)
        return real_read(descriptor, size)

    with patch(
        "nvidia_resiliency_ext.fault_tolerance.scheduler_exclusion.os.read",
        side_effect=recording_read,
    ):
        assert excluded_current_array_task(
            str(tmp_path),
            env=_environment(),
            now=_timestamp("2026-08-05T12:15:00Z"),
        ) == SlurmArrayTaskGeneration("123", "7", 2)

    assert read_sizes[0] == 8 * 1024
    assert read_sizes[1:] == [(1024 * 1024 + 1) - 8 * 1024]


def test_matching_generation_ignores_malformed_expiry_for_other_task(tmp_path):
    _write_decision(
        tmp_path,
        entries=[
            {
                "task_id": "8",
                "restart_count": 2,
                "valid_until": "invalid",
            },
            {
                "task_id": "7",
                "restart_count": 2,
                "valid_until": "2026-08-05T12:30:00Z",
            },
        ],
    )

    assert excluded_current_array_task(
        str(tmp_path),
        env=_environment(),
        now=_timestamp("2026-08-05T12:15:00Z"),
    ) == SlurmArrayTaskGeneration("123", "7", 2)


def test_matching_generation_with_malformed_expiry_fails_open(tmp_path):
    _write_decision(
        tmp_path,
        entries=[
            {
                "task_id": "7",
                "restart_count": 2,
                "valid_until": "invalid",
            }
        ],
    )

    assert excluded_current_array_task(str(tmp_path), env=_environment()) is None


@pytest.mark.parametrize(
    ("env_overrides", "now"),
    [
        ({"SLURM_RESTART_COUNT": "3"}, "2026-08-05T12:15:00Z"),
        ({"SLURM_ARRAY_TASK_ID": "8"}, "2026-08-05T12:15:00Z"),
        ({}, "2026-08-05T12:30:00Z"),
    ],
)
def test_stale_or_different_generation_is_not_excluded(tmp_path, env_overrides, now, caplog):
    _write_decision(tmp_path)

    with caplog.at_level(logging.INFO):
        assert (
            excluded_current_array_task(
                str(tmp_path),
                env=_environment(**env_overrides),
                now=_timestamp(now),
            )
            is None
        )

    expected_outcome = "expired" if not env_overrides else "not_excluded"
    assert f"outcome={expected_outcome}" in _scheduler_check_message(caplog)


def test_non_node0_does_not_open_artifact_or_log_check(tmp_path, caplog):
    with (
        caplog.at_level(logging.INFO),
        patch("nvidia_resiliency_ext.fault_tolerance.scheduler_exclusion.os.open") as open_file,
    ):
        assert (
            excluded_current_array_task(str(tmp_path), env=_environment(SLURM_NODEID="1")) is None
        )
    open_file.assert_not_called()
    assert not any(
        "Scheduler Exclusion FT check" in record.getMessage() for record in caplog.records
    )


@pytest.mark.parametrize(
    "writer",
    [
        lambda path: path.write_text("not-json\n", encoding="utf-8"),
        lambda path: path.write_text(json.dumps({"type": "decision"}) + "\n", encoding="utf-8"),
        lambda path: path.write_bytes(b"{" + b"x" * (1024 * 1024)),
    ],
)
def test_malformed_decision_fails_open(tmp_path, writer):
    path = tmp_path / "scheduler_exclusion.123.jsonl"
    writer(path)

    assert excluded_current_array_task(str(tmp_path), env=_environment()) is None


def test_wrong_job_or_schema_fails_open(tmp_path):
    _write_decision(tmp_path, job_id="other")
    assert excluded_current_array_task(str(tmp_path), env=_environment()) is None

    _write_decision(tmp_path, schema_version=2)
    assert excluded_current_array_task(str(tmp_path), env=_environment()) is None


def test_missing_decision_and_relative_directory_fail_open(tmp_path, caplog):
    with caplog.at_level(logging.INFO):
        assert excluded_current_array_task(str(tmp_path), env=_environment()) is None
    assert "outcome=missing" in _scheduler_check_message(caplog)

    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert excluded_current_array_task("relative", env=_environment()) is None
    assert "outcome=invalid" in _scheduler_check_message(caplog)


def test_io_failure_is_observable_and_fails_open(tmp_path, caplog):
    with (
        caplog.at_level(logging.INFO),
        patch(
            "nvidia_resiliency_ext.fault_tolerance.scheduler_exclusion.os.open",
            side_effect=OSError("storage unavailable"),
        ),
    ):
        assert excluded_current_array_task(str(tmp_path), env=_environment()) is None

    assert "outcome=io_error" in _scheduler_check_message(caplog)
