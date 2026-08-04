Scheduler Exclusion
===================

Scheduler Exclusion prevents NVRx from reusing a Slurm array-task generation
after the scheduler marks one of its nodes unavailable. The host-side
``nvrx-scheduler-exclusion-service`` queries Slurm outside the workload and
publishes a decision on storage mounted by every workload node. Slurm binaries
and credentials are not required inside the workload environment.

Deployment
----------

Slurm runs each array task's batch script on that task's first allocated node.
Only the lowest array task starts the service, which monitors the parent
``SLURM_ARRAY_JOB_ID``. The service can also monitor ``SLURM_JOB_ID`` for a
regular job and publish node decisions, but the current FT consumer supports
array-task decisions only.

.. code-block:: text

   first allocated node of the lowest array task
     |-- supervise nvrx-scheduler-exclusion-service
     |     |-- squeue: task generation, partition, and nodelist
     |     |-- scontrol: expand task nodelists
     |     |-- sinfo: query node state in partition-scoped batches
     |     |-- GET /scheduler-exclusions: current in-memory decision
     |     `-- atomically replace <shared>/scheduler_exclusion.<job-id>.jsonl
     |
     `-- srun workload
           `-- array-task Node0 reads the first JSONL decision

The batch script passes one shared directory to the service with
``--output-dir`` and to ``ft_launcher`` with
``--ft-scheduler-exclusion-dir``. NVRx derives the filename from
``SLURM_ARRAY_JOB_ID`` when present, otherwise ``SLURM_JOB_ID``. The directory
can also hold service logs and future diagnostic artifacts. The service process
is supervised with bounded backoff. Its last decision remains readable across
a process restart until the individual entries expire.

The batch script owns the supervisor lifecycle. It records the supervisor PID,
checks service readiness, sends ``SIGTERM`` on every exit path, and calls
``wait`` to reap it. ``SIGTERM`` lets the service stop its HTTP server and
scheduler monitor cleanly. Do not launch the service with an untracked trailing
``&``. Slurm process cleanup is a final safety net, not the primary lifecycle
mechanism.

``services/scheduler_exclusions/deploy/slurm_array.sbatch`` is the complete
reference. It starts the service only in the lowest array task, restarts it with
capped backoff, redirects service output to the shared artifact directory, and
passes the same directory to ``ft_launcher``. Supply the site-specific
allocation options and workload arguments when submitting it, for example:

.. code-block:: bash

   sbatch \
     --account=<account> \
     --partition=<partition> \
     --array=0-95 \
     --nodes=18 \
     --ntasks=18 \
     --ntasks-per-node=1 \
     --export=ALL,NVRX_SCHEDULER_EXCLUSION_DIR=/shared/nvrx/${USER}/scheduler-exclusions \
     services/scheduler_exclusions/deploy/slurm_array.sbatch \
       --nnodes=1728:1728 \
       --nproc-per-node=4 \
       <other-ft-launcher-options> \
       train.py <training-arguments>

Supported FT Shape
------------------

The current FT consumer supports Slurm job arrays with one ``ft_launcher``
process per allocated node. Only Node0 of each array task reads the decision.
The rendezvous replacement group must contain the complete array task, so
``replacement_group_size`` must equal ``SLURM_NNODES``. A smaller group is not
supported because non-Node0 peers could become eligible before Node0 publishes
the task exclusion.

Launch the workload step with ``srun --kill-on-bad-exit=1``. When an excluded
Node0 exits nonzero, this terminates the rest of that array task's workload step;
the batch script then exits nonzero and Slurm can replace the complete task from
the spare pool. The reference batch script implements these requirements.

Decision Artifact
-----------------

The artifact is JSONL. Its first two lines are machine-consumed decisions: the
array-task decision first and the node decision second. Remaining lines preserve
the node observations behind those decisions.

At a restart boundary, only Node0 of each array task reads the first line.
``SLURM_NODEID=0`` identifies that launcher; ``SLURM_PROCID=0`` is the fallback
for the supported one-launcher-per-node launch shape. A regular-job consumer
will read through the second line and check its scheduler-visible node name;
the current ``ft_launcher`` integration consumes array-task decisions only.

.. code-block:: json

   {"type":"decision","schema_version":1,"job_id":"12345","generated_at":"2026-08-04T19:00:00Z","scope":"array_task","excluded_array_tasks":[{"task_id":"7","restart_count":0,"valid_until":"2026-08-04T19:30:00Z"}]}
   {"type":"decision","schema_version":1,"job_id":"12345","generated_at":"2026-08-04T19:00:00Z","scope":"node","excluded_nodes":[{"node":"node-a","valid_until":"2026-08-04T19:30:00Z"}]}
   {"type":"observation","node":"node-a","state":"DRAIN","reason":"GPU failure","observed_at":"2026-08-04T19:00:00Z","valid_until":"2026-08-04T19:30:00Z","array_tasks":[{"task_id":"7","restart_count":0}]}

An array task is identified by ``(task_id, restart_count)``. The service obtains
both values from the same ``squeue --array`` row using ``ArrayTaskID`` and
``RestartCnt``. A requeued task retains its task ID but receives a higher restart
count, so an exclusion from the previous allocation does not apply to it. Each
node observation retains the task generation captured when that observation was
made; a partial later poll cannot remap stale evidence onto a requeued task.

If several unavailable nodes map to one task generation, ``valid_until`` is the
latest expiry among its currently valid node observations. The task remains
excluded while any contributing observation remains valid. Task generations
are deduplicated and sorted numerically in the decision record.

The node decision contains every currently unavailable node for both array and
regular jobs. Each node has its own ``valid_until`` derived from its observation
time. A regular job has an empty array-task decision because it has no task
generation mapping.

Publication uses a temporary file in the destination directory, followed by
``flush``, ``fsync``, and ``os.replace``. A reader that opened the old path keeps
reading the complete old inode; a later reader gets the complete new inode.
Readers never observe a partially written or mixed artifact.

A complete poll with no exclusions publishes two empty decisions. A partial poll
publishes the merged unexpired cache when at least one scheduler batch succeeds.
Allocation-discovery failure or a poll with no successful scheduler batches
leaves the previous artifact unchanged. Publication failure is logged and
reported by ``GET /stats`` without stopping scheduler polling.

Scheduler Query and Cache
-------------------------

The service refreshes every 10 minutes and retains observations for 30 minutes.
Each poll performs one array allocation query and runs serial ``sinfo`` batches
of at most 1024 nodes. A batch gets one immediate retry. Two consecutive failed
batches stop the poll to avoid amplifying scheduler trouble.

States ``DOWN``, ``DRAIN``, ``DRAINED``, ``DRAINING``, ``FAIL``, ``FAILING``,
and ``NO_RESPOND`` are unavailable. Slurm represents an unresponsive node by
appending ``*`` to its state; the service normalizes such states to
``NO_RESPOND``. A successful allocatable observation removes the node from the
cache. Otherwise, an exclusion expires after 30 minutes without confirmation.

Missing rows, empty or ``UNKNOWN`` states, incomplete running-allocation rows,
and empty nodelist expansions are inconclusive rather than unavailable. The
service retries an incomplete node-state batch once. If scheduler data remains
incomplete, that batch does not change the cache; unexpired prior observations
remain in effect and no new exclusion is inferred from missing information.

HTTP Operations
---------------

The service exposes the same task and node exclusions through HTTP and shared
storage. The JSONL form splits them into two leading records for bounded reads;
the HTTP response combines both lists into one cache-only response:

* ``GET /healthz`` reports process health and the Slurm job ID.
* ``GET /scheduler-exclusions`` returns ``excluded_array_tasks`` and
  ``excluded_nodes``. It returns ``503`` until a cache snapshot is available.
* ``GET /stats`` reports polling, cache, and decision-publication diagnostics.
* ``POST /refresh`` queues a refresh and returns ``202`` immediately.

These endpoints never perform scheduler I/O in the request handler. The worker
coalesces concurrent refresh requests. The NVRx file consumer does not depend
on HTTP availability at a restart boundary.

FT-Side Observability
---------------------

At each rendezvous boundary, every array-task Node0 emits one INFO record for
the synchronous FT check:

.. code-block:: text

   Scheduler Exclusion FT check job_id=123 round=4 task_id=7 restart_count=2 outcome=not_excluded elapsed_ms=0.420

``elapsed_ms`` starts after Node0 detection and covers reading the current task
generation from the environment, opening and reading the first JSONL record,
JSON decoding, and matching that generation. It measures the synchronous
decision-check latency; it does not include the service's background Slurm
polling. Outcomes are ``excluded``, ``not_excluded``,
``expired``, ``missing``, ``invalid``, ``io_error``, and ``not_applicable``.
Non-Node0 launchers neither read the artifact nor emit this record.
Task leaders perform their checks concurrently. Post-run analysis therefore
uses the maximum ``elapsed_ms`` for each ``(job_id, round)`` rather than the sum
across tasks. That maximum represents the round only when every expected
array-task Node0 emitted a sample; with incomplete coverage it is a lower bound.
The full distribution remains useful for identifying shared-filesystem tail
latency.

The existing ``rendezvous_started`` and ``rendezvous_completed`` profiling
events measure total rendezvous time, including replacement or quorum wait.
That duration is an operational consequence of an exclusion, not synchronous
artifact-check overhead. Artifact ``generated_at`` measures decision age and
must not be interpreted as processing latency.

Configuration
-------------

Set the shared directory with ``--output-dir`` or
``NVRX_SCHEDULER_EXCLUSION_DIR``. Other CLI options have matching environment
variables under the ``NVRX_SCHEDULER_EXCLUSION_`` prefix.

.. list-table::
   :header-rows: 1

   * - Environment suffix
     - Default
   * - ``DIR``
     - disabled; required for decision publication
   * - ``HOST``
     - ``127.0.0.1``
   * - ``PORT``
     - ``18080``
   * - ``SLURM_BIN_DIR``
     - use ``PATH``
   * - ``SLURM_CONF``
     - use inherited environment
   * - ``REFRESH_INTERVAL_SECONDS``
     - ``600``
   * - ``CACHE_TTL_SECONDS``
     - ``1800``
   * - ``QUERY_TIMEOUT_SECONDS``
     - ``30``
   * - ``BATCH_SIZE``
     - ``1024``

``NVRX_SCHEDULER_EXCLUSION_DIR``,
``NVRX_SCHEDULER_EXCLUSION_SLURM_BIN_DIR``, and
``NVRX_SCHEDULER_EXCLUSION_SLURM_CONF`` must be absolute when set. The
scheduler-exclusion directory must be on a POSIX-compatible filesystem visible
from the service host and workload. The service owns filenames within it.

Host Artifact
-------------

The service can be built as a standalone ``.pyz`` and run with the service
host's Python 3.10-or-newer interpreter. NVRx does not need to be installed on
that host. Building the wheel does not build or publish the zipapp. The
deployment owner builds it from the same NVRx revision as the workload, assigns
it an immutable version or commit-based path, and stages it on storage visible
to the batch script. Build and deployment assets are under
``services/scheduler_exclusions``. Set
``NVRX_SCHEDULER_EXCLUSION_ARTIFACT`` to the staged zipapp path when using the
reference launcher.
