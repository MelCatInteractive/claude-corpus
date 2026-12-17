"""Shared paths for setup, archive and search."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude").expanduser().resolve()
PROJECTS = CONFIG / "projects"
SOURCE = ROOT / "corpus" / "source.txt"
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PROFILE = VENV / "corpus-profile"
GPU = PROFILE.exists() and PROFILE.read_text().strip() == "gpu"

EMBEDDER = "bge-small-en-v1.5"
CROSS_ENCODER = "mxbai-rerank-large-v2"
RERANKER = CROSS_ENCODER if GPU else None


def model_path(name):
    if name not in (EMBEDDER, CROSS_ENCODER):
        raise ValueError(f"Unknown model: {name}")
    return ROOT / "models" / name


def check_profile():
    if ROOT.is_relative_to(PROJECTS.resolve()):
        raise SystemExit("Move Claude Corpus outside the Claude Code projects log directory.")
    if SOURCE.exists() and Path(SOURCE.read_text("utf-8")) != CONFIG:
        raise SystemExit("Different Claude profile. Restore CLAUDE_CONFIG_DIR or use a separate installation.")


def bind_profile():
    check_profile()
    if not PROJECTS.is_dir():
        raise SystemExit(f"No Claude projects directory at {PROJECTS}. Check CLAUDE_CONFIG_DIR.")
    if not SOURCE.exists():
        SOURCE.parent.mkdir(parents=True, exist_ok=True)
        SOURCE.write_text(str(CONFIG), encoding="utf-8")


def project_files():
    """Keep the raw archive and importer within the same profile, skipping linked files and directories."""
    def report(error):
        if not isinstance(error, FileNotFoundError):
            raise error

    for folder, dirs, files in PROJECTS.walk(on_error=report):
        dirs[:] = [name for name in dirs if not (folder / name).is_junction()]
        for name in files:
            path = folder / name
            if path.is_file(follow_symlinks=False):
                yield path
