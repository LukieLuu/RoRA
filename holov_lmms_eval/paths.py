from __future__ import annotations

import sys
from pathlib import Path


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def add_repo_root_to_syspath(repo_root: str | Path | None = None) -> Path:
    resolved = Path(repo_root).expanduser().resolve() if repo_root else default_repo_root()
    repo_root_str = str(resolved)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    return resolved
