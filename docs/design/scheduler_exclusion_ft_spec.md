# Scheduler Exclusion: FT Integration Specification

## Goal

Before forming a rendezvous round, NVRx must not reuse a Slurm array task whose
current allocation generation appears in the Scheduler Exclusion decision. The
FT path consumes the shared JSONL artifact; it does not query Slurm or call the
service at the restart boundary.

```text
nvrx-scheduler-exclusion-service
  -> atomically replaces scheduler_exclusion.<job_id>.jsonl
  -> first record: array-task decision; second record: node decision

array-task Node0
  -> reads first JSONL line
  -> validates its task generation
  -> raises UnhealthyNodeException when excluded
  -> existing exception path marks its replacement group unhealthy
       |
       `-> Slurm terminates that array task; a spare task may join
```

The existing rendezvous host already ignores unhealthy replacement groups.
Scheduler Exclusion adds no new host-side selection logic or process.

## FT Boundary

The FT side receives an optional absolute decision directory through launcher
configuration. When configured, it derives the job-specific artifact path and
reads only the array-task decision at a rendezvous boundary. It does not manage
the service or make HTTP or Slurm calls. Missing or invalid decisions fail open.

The [usage guide](../source/fault_tolerance/usage_guide.rst) owns CLI and YAML
enablement. The [integration guide](../source/fault_tolerance/integration/scheduler_exclusion_service.rst)
owns deployment, lifecycle, service configuration, decision format, and HTTP
behavior.

## Implementation

### 1. Decision reader

`src/nvidia_resiliency_ext/fault_tolerance/scheduler_exclusion.py` provides:

- shared Slurm metadata helpers for `SLURM_ARRAY_JOB_ID`,
  `SLURM_ARRAY_TASK_ID`, and strict `SLURM_RESTART_COUNT` parsing;
- local Node0 detection from `SLURM_NODEID`, with `SLURM_PROCID` as the
  one-launcher-per-node fallback;
- component-owned path derivation from the configured scheduler-exclusion
  directory;
- a bounded read of only the first JSONL line;
- strict validation of `type=decision`, `schema_version=1`, array job ID,
  task ID, restart count, and `valid_until`;
- a result that says whether the current `(task_id, restart_count)` is
  excluded.

`valid_until` is authoritative. `generated_at` is retained for diagnostics but
does not replace per-entry expiry. Unknown schema versions, malformed data,
I/O errors, job mismatches, expired entries, and absent files log a concise
warning and fail open.

Only Node0 of each array task reads the artifact. `SLURM_NODEID=0` is primary;
`SLURM_PROCID=0` is the supported fallback for one launcher per node.
Each check emits its outcome and monotonic elapsed time at INFO level. This
measures the synchronous FT overhead independently of total rendezvous time.

The FT reader consumes only the array-task decision. Node-scoped consumption
for regular jobs is a separate integration.

### 2. Generation-aware replacement-group identity

Represent a Slurm replacement group internally as an opaque generation token
derived from `(SLURM_ARRAY_TASK_ID, SLURM_RESTART_COUNT)`. All launchers in one
array task publish the same token. A requeued task therefore does not inherit an
exclusion attached to its previous allocation.

Keep `unhealthy_replacement_groups_<round>` as the exclusion key. Existing
node-local health-check failures and the array-task Node0 scheduler check both
reach the existing `UnhealthyNodeException` path. That path adds the current
generation token through the existing compare-and-set update.

### 3. Existing group-exclusion path

In the participant-side `pre_join_hook`:

1. Non-leader launchers perform no filesystem work and may publish their join.
2. Node0 reads and validates the decision.
3. For a clean or fail-open result, Node0 joins normally.
4. For an exclusion, Node0 raises `UnhealthyNodeException`. The existing catch
   path marks its generation in `unhealthy_replacement_groups_<round>` before
   propagating the exception.

With enough eligible spares, the round closes normally. Without enough nodes,
the round does not start and follows the existing rendezvous timeout behavior;
NVRx never weakens scheduler exclusion to manufacture quorum.

This first implementation relies on the normal full-task replacement-group
shape: the group cannot become complete without Node0. If
`replacement_group_size < SLURM_NNODES`, enough non-leader peers could become
eligible before Node0 publishes the unhealthy result. That configuration is
not protected by this implementation because there is no current deployment
that needs it. Supporting it later requires a round-scoped Node0-checked gate;
the service and decision artifact do not need to change.

### 4. Preserve existing lifecycle behavior

`UnhealthyNodeException` already exits `ft_launcher` non-zero without
permanently shutting down rendezvous. For a non-host array task, Slurm terminates
the task and a spare task can replace it.

Scheduler Exclusion does not change rendezvous-host recovery or implement
TCPStore host migration. Deployments use the existing lifecycle described in the
[singleton job-array guide](../source/fault_tolerance/examples/singleton_deployment.rst).

## Implementation Map

| Area | Responsibility |
| --- | --- |
| `fault_tolerance/scheduler_exclusion.py` | Parse identity and the first decision record; return the local task verdict. |
| `fault_tolerance/config.py` and launcher plumbing | Validate `--ft-scheduler-exclusion-dir` as an absolute path and pass it into rendezvous settings. |
| `fault_tolerance/ft_rendezvous_barrier.py` | Invoke the participant-side Node0 check and reuse the existing unhealthy-group exception path without changing host-side selection. |
| `tests/fault_tolerance/unit/` | Cover parsing, environment handling, exception propagation, and task generations. |
| FT usage and integration guides | Own user configuration and deployment behavior, respectively. |

## Verification

### Unit tests

- matching current generation is excluded;
- an omitted launcher option disables consumption and a relative directory is
  rejected;
- stale restart count, wrong array job, and expired entries are ignored;
- missing, malformed, oversized, or unsupported artifacts fail open;
- only array-task Node0 reads the file;
- an excluded Node0 raises `UnhealthyNodeException` and the existing exception
  path marks its generation unhealthy;
- requeued task generation is not excluded by an old decision;
- existing local health-check exclusion behavior remains intact.

Environment-specific E2E scenarios, commands, and artifacts are maintained with
the deployment validation harness rather than duplicated in this specification.

## Invariants

- Only array-task Node0 reads the decision artifact.
- A matching, unexpired `(job_id, task_id, restart_count)` prevents that task
  generation from joining rendezvous.
- A requeued generation is not excluded by evidence for an earlier restart
  count.
- Missing, expired, malformed, or unreadable decisions fail open.
- Scheduler exclusions are never weakened to manufacture quorum.
- The FT path performs no Slurm or service I/O at the rendezvous boundary.
- Under the supported full-task replacement-group shape, an excluded generation
  cannot receive an active rank.
