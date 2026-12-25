"""Mirror probe results to a Runtrack server (https://github.com/hmmrlabs/runtrack).

Tracking is on only when `RUNTRACK_URL` is set. The run is named after the output directory and
records the commit it ran from. Nested result records become slash-separated metric names, such
as `siglip2-base-patch16-384/overlap_0.20-0.35/subtract/r1`.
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

from runtrack import Client

PROJECT = "med-jepa"
MAX_METRICS_PER_CALL = 128


def git(*args: str) -> str:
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
    info: dict[str, Any] = {"command": sys.argv, "host": socket.gethostname()}
    sha = git("rev-parse", "HEAD")
    if sha:
        info.update(
            sha=sha,
            branch=git("rev-parse", "--abbrev-ref", "HEAD"),
            dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
            remote=re.sub(r"//[^/@]+@", "//", git("remote", "get-url", "origin")),
        )
    return info


def scalars(record: dict[str, Any], prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(scalars(value, f"{name}/"))
        elif isinstance(value, int | float) and not isinstance(value, bool):
            if math.isfinite(value):
                out[name] = float(value)
    return out


def tracked[T: dict](probe: Callable[..., T]) -> Callable[..., T]:
    """Start the run before the probe does anything, log its `encoders` results when it returns,
    and record the traceback if it raises."""

    @functools.wraps(probe)
    def wrapper(cfg: Any, *args: Any, **kwargs: Any) -> T:
        url = os.environ.get("RUNTRACK_URL")
        if not url:
            return probe(cfg, *args, **kwargs)
        config = json.loads(json.dumps(asdict(cfg), default=str))
        config["source"] = src = source()
        revision = src.get("sha", "") + ("-dirty" if src.get("dirty") else "")
        run = Client(url).start(
            PROJECT,
            Path(cfg.output_dir).name,
            model=",".join(cfg.encoders),
            revision=revision,
            config=config,
        )
        try:
            result = probe(cfg, *args, **kwargs)
        except BaseException as error:
            status = "cancelled" if isinstance(error, KeyboardInterrupt) else "failed"
            run.finish(status, error="".join(traceback.format_exception(error)))
            raise
        metrics = scalars({k: v["summary"] for k, v in result["encoders"].items()})
        names = sorted(metrics)
        for start in range(0, len(names), MAX_METRICS_PER_CALL):
            run.log(0, metrics={n: metrics[n] for n in names[start : start + MAX_METRICS_PER_CALL]})
        run.finish()
        return result

    return wrapper
