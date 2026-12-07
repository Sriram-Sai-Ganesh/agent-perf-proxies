import os
import sqlite3
import time
from contextlib import closing

import pytest
from env_alfworld import adapter, catalog

from core import store
from core.schema import TaskRow


@pytest.fixture
def job_ids(monkeypatch):
    class Game:
        def close(self):
            pass

    monkeypatch.setattr(adapter, "ALFWorld", Game)
    return [("alfworld/pick_two_obj_and_place/" + label, "train") for label in ("slow", "killed", "quick")]


def game_row(job):
    task_id, split = job
    env, task_type, variation = task_id.split("/")
    return TaskRow(task_id, env, task_type, variation, split, 1, ["look"], "Example task")


def test_catalog_resumes_after_timeout_and_worker_death(tmp_path, monkeypatch, job_ids):
    def plan(_, job):
        if job == job_ids[0]:
            time.sleep(30)
        if job == job_ids[1]:
            os._exit(9)
        return game_row(job)

    out = tmp_path / "catalog.parquet"
    monkeypatch.setattr(adapter, "_catalog_row", plan)
    with pytest.raises(SystemExit, match="2 of 3 games still need a row"):
        catalog.build_catalog(job_ids, "inputs", out, workers=2, timeout=1)
    assert not out.exists()
    with closing(sqlite3.connect(str(out) + ".sqlite")) as db:
        assert dict(db.execute("SELECT task_id, outcome FROM results")) == {
            job_ids[0][0]: "timeout",
            job_ids[1][0]: "worker_exited",
            job_ids[2][0]: "completed",
        }

    def retry(_, job):
        assert job != job_ids[2], "the completed game should come from the checkpoint"
        return game_row(job)

    monkeypatch.setattr(adapter, "_catalog_row", retry)
    catalog.build_catalog(job_ids, "inputs", out, workers=1, timeout=5)
    assert [row["task_id"] for row in store.read_parquet(out)] == [job[0] for job in job_ids]
    with pytest.raises(SystemExit, match="different games or planner code"):
        catalog.build_catalog(job_ids, "other inputs", out, workers=1, timeout=5)


def test_completed_row_survives_interrupt(tmp_path, monkeypatch, job_ids):
    def plan(_, job):
        if job == job_ids[0]:
            time.sleep(30)
        return game_row(job)

    def interrupt_on_progress(message, **_):
        if "| completed |" in message:
            raise KeyboardInterrupt

    out = tmp_path / "catalog.parquet"
    monkeypatch.setattr(adapter, "_catalog_row", plan)
    monkeypatch.setattr(catalog, "print", interrupt_on_progress, raising=False)
    with pytest.raises(KeyboardInterrupt):
        catalog.build_catalog(job_ids[::2], "inputs", out, workers=2, timeout=10)
    assert not out.exists()
    with closing(sqlite3.connect(str(out) + ".sqlite")) as db:
        assert list(db.execute("SELECT task_id, outcome FROM results")) == [(job_ids[2][0], "completed")]
