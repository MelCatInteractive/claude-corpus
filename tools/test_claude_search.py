"""Check import coverage, vector windows and word index coverage."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_fts  # noqa: E402
import claude_search  # noqa: E402


def run(counts=None):
    failed = []

    def check(ok, what):
        if not ok:
            failed.append(what)

    db = claude_search.connect()
    roles = ", ".join(f"'{r}'" for r in claude_search.ROLES)
    rows = {i for (i,) in db.execute("SELECT id FROM blocks")}
    (vec_ids,) = claude_search.load(("ids",))
    indexed_ids = set(vec_ids[:, 0].tolist())
    gap = len(rows - indexed_ids)
    check(not (indexed_ids - rows), "vectors refer to missing rows")
    check(gap == 0, f"{gap} rows have no vectors")
    stored = np.bincount(vec_ids[:, 0])
    short = sum(1 for i, role, tool, args, text in db.execute(
        f"SELECT id, role, tool, input, text FROM blocks WHERE role IN ({roles})")
        if i < len(stored) and 0 < stored[i] < len(claude_search.windows(claude_search.readable(role, tool, text, args))))
    check(short == 0, f"{short} rows are missing some of their windows")
    if claude_fts.FTS.exists():
        fts = claude_fts.connect()
        indexed = fts.execute("SELECT count(*) FROM fts").fetchone()[0]
        fts.close()
        check(indexed == len(rows), f"the word index holds {indexed} rows of {len(rows)}")
    else:
        check(False, "word index missing")
    db.close()
    if counts:
        check(counts["user_missing"] == 0, f"{counts['user_missing']} user messages in the logs are missing "
                                          f"({counts['missing_sessions']} sessions, {counts['missing_days']} days)")
        check(counts["differ"] == 0, f"{counts['differ']} rows no longer match their log")
    return failed


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    problems = run()
    if problems:
        sys.exit("\n".join(problems))
    print("Archive integrity checks passed.")
