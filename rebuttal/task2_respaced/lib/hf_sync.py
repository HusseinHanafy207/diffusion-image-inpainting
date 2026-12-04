"""Hugging Face upload / restore helpers for Task 2 (token never logged)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)


class HFSync:
    """Sync a local Task 2 runs directory with a private HF model repo."""

    def __init__(
        self,
        *,
        repo_id: str,
        token: str,
        remote_prefix: str = "rebuttal/task2_respaced",
        max_retries: int = 5,
        retry_backoff_s: float = 2.0,
    ) -> None:
        if not token:
            raise ValueError("HF token is empty")
        if not repo_id:
            raise ValueError("HF repo_id is empty")
        # Import lazily so CPU unit tests can mock this module.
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
        # Whoami confirms the token works without printing the token.
        user = self.api.whoami(token=self.token)
        return {
            "repo_id": self.repo_id,
            "repo_type": "model",
            "siblings": len(getattr(info, "siblings", []) or []),
            "user": user.get("name") if isinstance(user, dict) else str(user),
        }

    def _retry(self, fn, what: str):
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001 - surface HF network errors
                last_err = exc
                logger.warning(
                    "HF %s failed (attempt %d/%d): %s",
                    what,
                    attempt,
                    self.max_retries,
                    type(exc).__name__,
                )
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_s * attempt)
        assert last_err is not None
        raise RuntimeError(f"HF {what} failed after retries") from last_err

    def upload_file(self, local_path: str | Path, relative_remote: str | Path) -> str:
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

        return self._retry(_do, f"upload_file:{local_path.name}")

    def upload_paths(
        self,
        local_root: str | Path,
        relative_paths: Iterable[str | Path],
    ) -> list[str]:
        local_root = Path(local_root)
        uploaded: list[str] = []
        for rel in relative_paths:
            rel = Path(rel)
            local = local_root / rel
            if not local.is_file():
                continue
            uploaded.append(self.upload_file(local, rel))
        return uploaded

    def download_prefix(
        self,
        local_root: str | Path,
        *,
        allow_patterns: list[str] | None = None,
    ) -> Path:
        """Restore ``remote_prefix`` into ``local_root`` (parent of the prefix)."""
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

        self._retry(_do, "snapshot_download")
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
