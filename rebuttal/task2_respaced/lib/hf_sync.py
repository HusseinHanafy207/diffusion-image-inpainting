"""Hugging Face upload / restore helpers for Task 2 (token never logged).

Uses folder uploads (one commit per sync) to stay under HF commit rate limits.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)


class HFSync:
    """Sync a local Task 2 directory with a private HF model repo."""

    def __init__(
        self,
        *,
        repo_id: str,
        token: str,
        remote_prefix: str = "rebuttal/task2_respaced",
        max_retries: int = 5,
        retry_backoff_s: float = 5.0,
    ) -> None:
        if not token:
            raise ValueError("HF token is empty")
        if not repo_id:
            raise ValueError("HF repo_id is empty")
        from huggingface_hub import HfApi

        self.repo_id = repo_id
        self.token = token
        self.remote_prefix = remote_prefix.strip("/")
        self.max_retries = int(max_retries)
        self.retry_backoff_s = float(retry_backoff_s)
        self.api = HfApi(token=token)

    def remote_path(self, relative: str | Path) -> str:
        rel = str(relative).replace("\\", "/").lstrip("/")
        return f"{self.remote_prefix}/{rel}"

    def verify_access(self) -> dict:
        info = self.api.repo_info(repo_id=self.repo_id, repo_type="model")
        user = self.api.whoami(token=self.token)
        return {
            "repo_id": self.repo_id,
            "repo_type": "model",
            "siblings": len(getattr(info, "siblings", []) or []),
            "user": user.get("name") if isinstance(user, dict) else str(user),
        }

    def _retry(self, fn, what: str, *, raise_on_fail: bool = True):
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                msg = str(exc)
                # Never echo tokens if a library includes them in an error.
                msg = msg.replace(self.token, "[REDACTED]")
                logger.warning(
                    "HF %s failed (attempt %d/%d): %s: %s",
                    what,
                    attempt,
                    self.max_retries,
                    type(exc).__name__,
                    msg[:300],
                )
                if attempt >= self.max_retries:
                    break
                # Rate limit: wait longer (skip sleep when backoff disabled, e.g. unit tests).
                if self.retry_backoff_s <= 0:
                    continue
                if "429" in msg or "rate limit" in msg.lower():
                    time.sleep(max(60.0, self.retry_backoff_s * attempt * 5))
                else:
                    time.sleep(self.retry_backoff_s * attempt)
        assert last_err is not None
        if raise_on_fail:
            raise RuntimeError(f"HF {what} failed after retries") from last_err
        logger.error("HF %s giving up; continuing without sync", what)
        return None

    def upload_file(
        self,
        local_path: str | Path,
        relative_remote: str | Path,
        *,
        raise_on_fail: bool = True,
    ) -> str | None:
        local_path = Path(local_path)
        if not local_path.is_file():
            raise FileNotFoundError(local_path)
        path_in_repo = self.remote_path(relative_remote)

        def _do():
            return self.api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=path_in_repo,
                repo_id=self.repo_id,
                repo_type="model",
                token=self.token,
            )

        return self._retry(
            _do, f"upload_file:{local_path.name}", raise_on_fail=raise_on_fail
        )

    def upload_folder(
        self,
        local_folder: str | Path,
        relative_remote: str | Path,
        *,
        raise_on_fail: bool = True,
        ignore_patterns: Iterable[str] | None = None,
    ) -> str | None:
        """Upload a whole folder in a single Hub commit."""
        local_folder = Path(local_folder)
        if not local_folder.is_dir():
            raise FileNotFoundError(local_folder)
        path_in_repo = self.remote_path(relative_remote)
        patterns = list(ignore_patterns or ["*.tmp", "**/__pycache__/**"])

        def _do():
            return self.api.upload_folder(
                folder_path=str(local_folder),
                path_in_repo=path_in_repo,
                repo_id=self.repo_id,
                repo_type="model",
                token=self.token,
                ignore_patterns=patterns,
            )

        return self._retry(
            _do, f"upload_folder:{local_folder.name}", raise_on_fail=raise_on_fail
        )

    def upload_files_one_commit(
        self,
        local_root: str | Path,
        relative_paths: Iterable[str | Path],
        *,
        raise_on_fail: bool = True,
        commit_message: str = "Task2 sync",
    ) -> str | None:
        """Upload many files in a single create_commit (rate-limit friendly)."""
        from huggingface_hub import CommitOperationAdd

        local_root = Path(local_root)
        ops: list[CommitOperationAdd] = []
        for rel in relative_paths:
            rel = Path(rel)
            local = local_root / rel
            if not local.is_file():
                continue
            ops.append(
                CommitOperationAdd(
                    path_in_repo=self.remote_path(rel),
                    path_or_fileobj=str(local),
                )
            )
        if not ops:
            return None

        def _do():
            return self.api.create_commit(
                repo_id=self.repo_id,
                repo_type="model",
                operations=ops,
                commit_message=commit_message,
                token=self.token,
            )

        return self._retry(
            _do, f"create_commit:{len(ops)}files", raise_on_fail=raise_on_fail
        )

    def upload_paths(
        self,
        local_root: str | Path,
        relative_paths: Iterable[str | Path],
        *,
        raise_on_fail: bool = True,
    ) -> list[str]:
        """Deprecated path-wise uploads; prefer upload_folder for rate limits."""
        local_root = Path(local_root)
        uploaded: list[str] = []
        for rel in relative_paths:
            rel = Path(rel)
            local = local_root / rel
            if not local.is_file():
                continue
            out = self.upload_file(local, rel, raise_on_fail=raise_on_fail)
            if out:
                uploaded.append(out)
        return uploaded

    def download_prefix(
        self,
        local_root: str | Path,
        *,
        allow_patterns: list[str] | None = None,
        raise_on_fail: bool = True,
    ) -> Path | None:
        from huggingface_hub import snapshot_download

        local_root = Path(local_root)
        local_root.mkdir(parents=True, exist_ok=True)
        patterns = allow_patterns or [f"{self.remote_prefix}/**"]

        def _do():
            return snapshot_download(
                repo_id=self.repo_id,
                repo_type="model",
                token=self.token,
                local_dir=str(local_root),
                allow_patterns=patterns,
            )

        out = self._retry(_do, "snapshot_download", raise_on_fail=raise_on_fail)
        if out is None:
            return None
        return local_root / self.remote_prefix

    def download_checkpoints(
        self,
        filenames: list[str],
        dest_dir: str | Path,
    ) -> dict[str, Path]:
        from huggingface_hub import hf_hub_download

        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        out: dict[str, Path] = {}
        for name in filenames:
            def _do(filename=name):
                return hf_hub_download(
                    repo_id=self.repo_id,
                    filename=filename,
                    repo_type="model",
                    token=self.token,
                    local_dir=str(dest_dir),
                )

            path = Path(self._retry(_do, f"download:{name}"))
            out[name] = path
        return out
