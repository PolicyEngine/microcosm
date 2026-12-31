"""A fake Hub of several dataset repositories, as ``HfApi`` serves them.

The fake emitter (``test_support.microcosm_build.emitter``) commits staged
bundles and release changes to its ``files``; the staging, verification and
publication commands read them back through ``hf_hub_download``. Nothing
reaches the network.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import httpx
from huggingface_hub.errors import RemoteEntryNotFoundError


class MultiRepositoryHub:
    """Several dataset repositories, as ``HfApi`` serves them.

    The fake emitter commits each bundle with it; it records each path's
    last commit, as ``get_paths_info`` does.
    """

    def __init__(self, cache: Path) -> None:
        self.cache = cache
        self.files: dict[tuple[str, str], bytes] = {}
        self.commits: list[dict] = []
        self.commit_of: dict[tuple[str, str], str] = {}
        self.sha = "0" * 40

    def paths(self, repository: str) -> list[str]:
        return sorted(path for repo, path in self.files if repo == repository)

    def file_exists(self, *, repo_id, filename, repo_type):
        assert repo_type == "dataset"
        return (repo_id, filename) in self.files

    def repo_info(self, *, repo_id, repo_type):
        assert repo_type == "dataset"
        return SimpleNamespace(sha=self.sha)

    def create_commit(
        self, *, repo_id, operations, commit_message, repo_type, parent_commit
    ):
        assert repo_type == "dataset"
        for operation in operations:
            content = operation.path_or_fileobj
            self.files[(repo_id, operation.path_in_repo)] = (
                content if isinstance(content, bytes) else Path(content).read_bytes()
            )
        self.commits.append(
            {
                "repo_id": repo_id,
                "paths": sorted(op.path_in_repo for op in operations),
            }
        )
        self.sha = hashlib.sha256(f"{commit_message}{len(self.commits)}".encode())
        self.sha = self.sha.hexdigest()[:40]
        for operation in operations:
            self.commit_of[(repo_id, operation.path_in_repo)] = self.sha
        return SimpleNamespace(oid=self.sha)

    def get_paths_info(self, *, repo_id, paths, expand, repo_type):
        assert expand and repo_type == "dataset"
        return [
            SimpleNamespace(
                path=path,
                last_commit=SimpleNamespace(oid=self.commit_of[(repo_id, path)]),
            )
            for path in paths
            if (repo_id, path) in self.commit_of
        ]

    def hf_hub_download(self, *, repo_id, filename, repo_type, **_options):
        if (repo_id, filename) not in self.files:
            raise _not_found(repo_id, filename)
        destination = self.cache / repo_id / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.files[(repo_id, filename)])
        return str(destination)


def _not_found(repo_id: str, filename: str) -> RemoteEntryNotFoundError:
    """The error huggingface_hub raises when the Hub answers 404 for a file."""
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
    response = httpx.Response(404, request=httpx.Request("HEAD", url))
    return RemoteEntryNotFoundError(
        f"{filename} is not in {repo_id}", response=response
    )
