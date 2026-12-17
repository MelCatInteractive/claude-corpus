"""Keep a gzipped copy of every file Claude Code writes under ~/.claude/projects, plus ~/.claude/history.jsonl.

Claude Code deletes old session logs; the database keeps the chats but not every field (effort, for one).
This keeps the files themselves, byte for byte, in corpus/raw/ with the same paths. A file is copied again
only when its size or modified time changed. Nothing in the archive is ever deleted: a source that was
deleted keeps its copy, and a source that shrank (rewritten or trimmed) keeps its old copy as
<name>.<date>.gz beside the new one.
"""
import gzip
import json
import shutil
from datetime import datetime

from paths import CONFIG, ROOT, bind_profile, project_files

RAW = ROOT / "corpus" / "raw"
MANIFEST = RAW / "manifest.json"


def files():
    for path in project_files():
        yield path, path.relative_to(CONFIG)
    history = CONFIG / "history.jsonl"
    if history.is_file(follow_symlinks=False):
        yield history, history.relative_to(CONFIG)


def save_manifest(seen):
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(seen), encoding="utf-8")
    tmp.replace(MANIFEST)


def archive(progress=None):
    """Copy new and changed files; returns (copied, kept_old, total_files)."""
    bind_profile()
    RAW.mkdir(parents=True, exist_ok=True)
    seen = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    todo = list(files())
    copied = kept = 0
    for n, (src, rel) in enumerate(todo, 1):
        key = rel.as_posix()
        try:
            st = src.stat()
        except FileNotFoundError:
            continue  # deleted between listing and copying
        sig = [st.st_size, st.st_mtime_ns]
        if seen.get(key) == sig and (RAW / (key + ".gz")).is_file():
            continue
        dest = RAW / (key + ".gz")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        try:
            with open(src, "rb") as fin, gzip.open(tmp, "wb", compresslevel=6) as fout:
                shutil.copyfileobj(fin, fout)
        except FileNotFoundError:
            tmp.unlink(missing_ok=True)
            continue  # vanished; the next run tries again
        if key in seen and dest.exists() and st.st_size < seen[key][0]:
            dest.rename(dest.with_name(f"{src.name}.{datetime.now():%Y%m%d-%H%M%S-%f}.gz"))
            kept += 1
        tmp.replace(dest)
        seen[key] = sig
        copied += 1
        if progress and n % 500 == 0:
            progress(n, len(todo))
        if copied % 500 == 0:
            save_manifest(seen)
    save_manifest(seen)
    if progress:
        progress(len(todo), len(todo))
    return copied, kept, len(todo)


if __name__ == "__main__":
    c, k, t = archive()
    print(f"archived {c} new or changed files of {t}; kept {k} older copies")
