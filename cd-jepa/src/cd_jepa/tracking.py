"""Mirror training records to a Runtrack server (https://github.com/hmmrlabs/runtrack).

Tracking is on only when `RUNTRACK_URL` is set. Step records are logged at their global step with
names prefixed `step/`; epoch records at their epoch number. Nested records become slash-separated
names, such as `val/manga_val/bidirectional_infill/sample_cosine`. Each run records the commit it
ran from as its revision (with `-dirty` when tracked files had uncommitted changes), and the
branch, remote, command line, and host in its config under `source`. A tracked run stops if the
server is unreachable.

Training entry points use `@tracked`, which starts the run before any slow setup (model downloads,
caches), so the run appears at once, and finishes it as failed, with the traceback, if training
raises.
"""

import functools
import json
import math
import os
import re
import socket
import subprocess
import sys
import traceback
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from runtrack import Client, Run

PROJECT = "cd-jepa"
# Runtrack accepts at most 128 metrics per log call; an epoch record with every eval mode has more.
MAX_METRICS_PER_CALL = 128


def git(*args: str) -> str:
    """Output of a git command run in this package's checkout, or "" outside one."""
    try:
        result = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip()


def source() -> dict[str, Any]:
    """Where the running code came from: commit, branch, remote, uncommitted changes, command."""
    info: dict[str, Any] = {"command": sys.argv, "host": socket.gethostname()}
    sha = git("rev-parse", "HEAD")
    if sha:
        info.update(
            sha=sha,
            branch=git("rev-parse", "--abbrev-ref", "HEAD"),
            dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
            # strip any credentials embedded in the remote URL
            remote=re.sub(r"//[^/@]+@", "//", git("remote", "get-url", "origin")),
        )
    return info


def run_name(output_dir: Path) -> str:
    """The output directory's name, with its parent's when nested one level inside `runs/`, so
    outputs such as `runs/v5_stability.6E1WqaNP/42-masked` stay distinct across batches."""
    if output_dir.parent.parent.name == "runs":
        return f"{output_dir.parent.name}/{output_dir.name}"
    return output_dir.name


def start_run(cfg: Any) -> Run | None:
    """Start a run named after the output directory, with the training config and the commit it
    ran from. Child processes, such as the async flow eval worker, inherit `RUNTRACK_RUN_ID` and
    log to the same run."""
    url = os.environ.get("RUNTRACK_URL")
    if not url:
        return None
    config = json.loads(json.dumps(asdict(cfg), default=str))
    config["source"] = src = source()
    revision = src.get("sha", "") + ("-dirty" if src.get("dirty") else "")
    model = str(getattr(cfg, "llm_model_id", "") or "")
    run = Client(url).start(
        PROJECT, run_name(Path(cfg.output_dir)), model=model, revision=revision, config=config
    )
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


def fail(run: Run | None, error: BaseException) -> None:
    """Finish the run as failed (cancelled for Ctrl-C) with the traceback. Never raises, so a
    tracking problem cannot hide the training error."""
    if run is None:
        return
    status = "cancelled" if isinstance(error, KeyboardInterrupt) else "failed"
    try:
        run.finish(status, error="".join(traceback.format_exception(error)))
    except Exception as problem:  # report it and let the training error propagate
        print(f"runtrack: could not record the failure: {problem}", file=sys.stderr)


def tracked[T](train: Callable[..., T]) -> Callable[..., T]:
    """Start the run for `train(cfg, ...)` before it does anything, finish it when it returns, and
    record the traceback if it raises. Inside, `current_run()` gives the run."""

    @functools.wraps(train)
    def wrapper(cfg: Any, *args: Any, **kwargs: Any) -> T:
        run = start_run(cfg)
        try:
            result = train(cfg, *args, **kwargs)
        except BaseException as error:
            fail(run, error)
            raise
        finish(run)
        return result

    return wrapper
