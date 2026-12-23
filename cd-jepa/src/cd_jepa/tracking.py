"""Mirror training records to a Runtrack server (https://github.com/hmmrlabs/runtrack).

Tracking is on only when `RUNTRACK_URL` is set. Step records are logged at their global step with
names prefixed `step/`; epoch records at their epoch number. Nested records become slash-separated
names, such as `val/manga_val/bidirectional_infill/sample_cosine`. A tracked run stops if the
server is unreachable.
"""

import json
import math
import os
from dataclasses import asdict
from typing import Any

from runtrack import Client, Run

PROJECT = "cd-jepa"
# Runtrack accepts at most 128 metrics per log call; an epoch record with every eval mode has more.
MAX_METRICS_PER_CALL = 128


def start_run(cfg: Any) -> Run | None:
    """Start a run named after the output directory, with the training config. Child processes,
    such as the async flow eval worker, inherit `RUNTRACK_RUN_ID` and log to the same run."""
    url = os.environ.get("RUNTRACK_URL")
    if not url:
        return None
    config = json.loads(json.dumps(asdict(cfg), default=str))
    run = Client(url).start(PROJECT, cfg.output_dir.name, config=config)
    os.environ["RUNTRACK_RUN_ID"] = run.id
    return run


def current_run() -> Run | None:
    """The run a parent process started, for logging from a child process."""
    url, run_id = os.environ.get("RUNTRACK_URL"), os.environ.get("RUNTRACK_RUN_ID")
    if not url or not run_id:
        return None
    return Run(Client(url), run_id)


def scalars(record: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Numeric leaves of a nested record. Lists, strings, and NaN or infinite values are left out
    because Runtrack stores only finite numbers; metrics.jsonl keeps them."""
    out: dict[str, float] = {}
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(scalars(value, f"{name}/"))
        elif isinstance(value, int | float) and not isinstance(value, bool):
            if math.isfinite(value):
                out[name] = float(value)
    return out


def log(run: Run | None, step: int, metrics: dict[str, float]) -> None:
    if run is None:
        return
    names = sorted(metrics)
    for start in range(0, len(names), MAX_METRICS_PER_CALL):
        chunk = names[start : start + MAX_METRICS_PER_CALL]
        run.log(step, metrics={name: metrics[name] for name in chunk})


def log_step(run: Run | None, global_step: int, record: dict[str, Any]) -> None:
    log(run, global_step, scalars(record, "step/"))


def log_epoch(run: Run | None, epoch: int, record: dict[str, Any]) -> None:
    log(run, epoch, scalars(record))


def finish(run: Run | None) -> None:
    if run is not None:
        run.finish()
