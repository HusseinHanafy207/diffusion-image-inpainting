"""Unit tests for HF sync helpers (no network)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rebuttal.task2_respaced.lib.hf_sync import HFSync


def test_remote_path_join() -> None:
    sync = object.__new__(HFSync)
    sync.remote_prefix = "rebuttal/task2_respaced"
    assert sync.remote_path("runs/a.json") == "rebuttal/task2_respaced/runs/a.json"
    assert sync.remote_path(Path("runs/b.json")) == "rebuttal/task2_respaced/runs/b.json"


def test_upload_file_uses_retry_and_hides_token(tmp_path: Path) -> None:
    sync = object.__new__(HFSync)
    sync.repo_id = "user/repo"
    sync.token = "SECRET_TOKEN_VALUE"
    sync.remote_prefix = "rebuttal/task2_respaced"
    sync.max_retries = 3
    sync.retry_backoff_s = 0.0

    calls = {"n": 0}

    class Api:
        def upload_file(self, **kwargs):
            calls["n"] += 1
            assert "SECRET_TOKEN_VALUE" not in str(kwargs.get("path_or_fileobj"))
            if calls["n"] < 2:
                raise RuntimeError("transient")
            return kwargs["path_in_repo"]

    sync.api = Api()
    f = tmp_path / "a.json"
    f.write_text("{}", encoding="utf-8")
    out = sync.upload_file(f, "runs/a.json")
    assert out == "rebuttal/task2_respaced/runs/a.json"
    assert calls["n"] == 2


def test_verify_access_shape() -> None:
    sync = object.__new__(HFSync)
    sync.repo_id = "user/repo"
    sync.token = "SECRET"

    class Api:
        def repo_info(self, repo_id, repo_type="model"):
            return SimpleNamespace(siblings=[1, 2])

        def whoami(self, token):
            assert token == "SECRET"
            return {"name": "alice"}

    sync.api = Api()
    info = sync.verify_access()
    assert info["user"] == "alice"
    assert info["siblings"] == 2


def test_upload_folder_soft_fail(tmp_path: Path) -> None:
    sync = object.__new__(HFSync)
    sync.repo_id = "user/repo"
    sync.token = "SECRET_TOKEN_VALUE"
    sync.remote_prefix = "rebuttal/task2_respaced"
    sync.max_retries = 2
    sync.retry_backoff_s = 0.0

    class Api:
        def upload_folder(self, **kwargs):
            raise RuntimeError("429 Too Many Requests SECRET_TOKEN_VALUE")

    sync.api = Api()
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "a.csv").write_text("x", encoding="utf-8")
    out = sync.upload_folder(folder, "runs/run", raise_on_fail=False)
    assert out is None


def test_upload_files_one_commit(tmp_path: Path) -> None:
    sync = object.__new__(HFSync)
    sync.repo_id = "user/repo"
    sync.token = "SECRET"
    sync.remote_prefix = "rebuttal/task2_respaced"
    sync.max_retries = 1
    sync.retry_backoff_s = 0.0

    class Api:
        def create_commit(self, **kwargs):
            assert len(kwargs["operations"]) == 2
            return "ok"

    sync.api = Api()
    (tmp_path / "a.json").write_text("{}", encoding="utf-8")
    (tmp_path / "b.json").write_text("{}", encoding="utf-8")
    out = sync.upload_files_one_commit(tmp_path, ["a.json", "b.json"])
    assert out == "ok"
