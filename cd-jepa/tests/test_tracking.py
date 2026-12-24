import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import pytest
from runtrack import make_server

from cd_jepa import tracking


@dataclass
class Config:
    output_dir: Path
    lr: float


@pytest.fixture
def server_url(tmp_path: Path) -> Iterator[str]:
    server = make_server("127.0.0.1", 0, tmp_path / "runs.sqlite3")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def get(url: str) -> dict:
    with urlopen(url) as response:
        return json.load(response)


def test_off_without_runtrack_url(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("RUNTRACK_URL", raising=False)
    run = tracking.start_run(Config(tmp_path / "v9", 1e-3))
    assert run is None
    tracking.log_step(run, 1, {"loss": 1.0})
    tracking.finish(run)


def test_logs_steps_epochs_and_child_records(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, server_url: str
) -> None:
    monkeypatch.setenv("RUNTRACK_URL", server_url)
    monkeypatch.delenv("RUNTRACK_RUN_ID", raising=False)
    run = tracking.start_run(Config(tmp_path / "v9-flow", 5e-4))
    assert run is not None
    tracking.log_step(run, 25, {"total": 0.8, "max_step_bubble_ids": [1, 2], "nan": float("nan")})
    many = {f"m{i:03d}": float(i) for i in range(300)}
    tracking.log_epoch(run, 1, {"train": {"flow": 0.5}, "val": {"manga_val": many}})
    tracking.log_epoch(tracking.current_run(), 2, {"selection_score": 0.3})
    tracking.finish(run)

    details = get(f"{server_url}/api/runs/{run.id}")
    assert details["name"] == "v9-flow" and details["config"]["lr"] == 5e-4
    assert "nan" not in " ".join(details["metrics"])
    assert "step/max_step_bubble_ids" not in details["metrics"]
    series = get(f"{server_url}/api/runs/{run.id}/series?metric=step/total")["points"]
    assert series == [[25, 0.8]]
    deep = get(f"{server_url}/api/runs/{run.id}/series?metric=val/manga_val/m299")["points"]
    assert deep == [[1, 299.0]]
    child = get(f"{server_url}/api/runs/{run.id}/series?metric=selection_score")["points"]
    assert child == [[2, 0.3]]
    runs = get(f"{server_url}/api/runs?project=cd-jepa")["runs"]
    assert [r["status"] for r in runs] == ["completed"]


def test_runs_record_their_commit_and_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, server_url: str
) -> None:
    monkeypatch.setenv("RUNTRACK_URL", server_url)
    monkeypatch.delenv("RUNTRACK_RUN_ID", raising=False)
    run = tracking.start_run(Config(tmp_path / "runs" / "v5_stability.abc" / "42-masked", 1e-3))
    assert run is not None
    tracking.finish(run)

    details = get(f"{server_url}/api/runs/{run.id}")
    assert details["name"] == "v5_stability.abc/42-masked"
    src = details["config"]["source"]
    assert src["command"] and src["host"]
    sha = tracking.git("rev-parse", "HEAD")
    if sha:  # running from a git checkout
        assert details["revision"].removesuffix("-dirty") == sha == src["sha"]
        assert details["revision"].endswith("-dirty") == src["dirty"]
        if "://" in src["remote"]:
            assert "@" not in src["remote"].split("//")[-1].split("/")[0]


def test_run_name_keeps_nested_parents() -> None:
    assert tracking.run_name(Path("cd-jepa/runs/v6_jepa_qwen3_4b")) == "v6_jepa_qwen3_4b"
    assert tracking.run_name(Path("v4")) == "v4"
    assert tracking.run_name(Path("/tmp/x/v9-flow")) == "v9-flow"
    assert tracking.run_name(Path("/x/runs/v5_stability.q/42-masked")) == "v5_stability.q/42-masked"


def test_tracked_starts_first_and_records_the_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, server_url: str
) -> None:
    monkeypatch.setenv("RUNTRACK_URL", server_url)
    seen = []

    @tracking.tracked
    def train(cfg: Config) -> str:
        run = tracking.current_run()
        assert run is not None  # the run exists before any setup
        seen.append(get(f"{server_url}/api/runs/{run.id}")["status"])
        if cfg.lr < 0:
            raise RuntimeError("Failed to find C compiler")
        return "best.pt"

    assert train(Config(tmp_path / "ok", 1e-3)) == "best.pt"
    with pytest.raises(RuntimeError, match="C compiler"):
        train(Config(tmp_path / "broken", -1.0))
    runs = {r["name"]: r for r in get(f"{server_url}/api/runs")["runs"]}
    assert seen == ["running", "running"]
    assert runs["ok"]["status"] == "completed"
    failed = get(f"{server_url}/api/runs/{runs['broken']['id']}")
    assert failed["status"] == "failed"
    assert "RuntimeError: Failed to find C compiler" in failed["error"]


def test_failure_is_raised_even_if_runtrack_is_gone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, server_url: str
) -> None:
    monkeypatch.setenv("RUNTRACK_URL", server_url)

    def unreachable(self: object, *args: object, **kwargs: object) -> None:
        raise OSError("connection refused")

    @tracking.tracked
    def train(cfg: Config) -> None:
        monkeypatch.setattr(tracking.Run, "finish", unreachable)
        raise ValueError("training broke")

    with pytest.raises(ValueError, match="training broke"):
        train(Config(tmp_path / "gone", 1e-3))
