"""Word search (BM25) over the corpus, for hybrid ranking: corpus/claude_fts.sqlite, an SQLite FTS5 index.

    python tools/claude_fts.py          (the update runs this for new blocks)

A separate, derived file: the database it's built from is never touched, and deleting this rebuilds it from scratch.
Each block's readable text is indexed (a tool call with its full input).

Use unicode61 to split paths and filenames into searchable terms. Quote each term before joining with OR.
"""

import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_search  # noqa: E402

FTS = claude_search.ROOT / "corpus" / "claude_fts.sqlite"
WORD = re.compile(r"\w+")
# Words in nearly every block: they add nothing to BM25's ranking and each costs a scan of half the index.
STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being it its this that
these those i me my we our you your he him his she her they them their what which who whom when where why how did do
does done doing have has had having can could would should will shall may might must not no so than then there here
about into over after before again also just only very any some all each more most other such own same too up down
out off s t don didn doesn isn wasn weren won wouldn shouldn couldn hasn haven hadn""".split())


def connect(write=False):
    if write:
        db = sqlite3.connect(FTS, timeout=60)
        db.execute("PRAGMA journal_mode = WAL")
        db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(text)")
        return db
    return sqlite3.connect(f"{FTS.as_uri()}?mode=ro", uri=True, timeout=30)


def update():
    """Index the blocks not indexed yet. Returns how many were added."""
    db = connect(write=True)
    last = db.execute("SELECT coalesce(max(rowid), 0) FROM fts").fetchone()[0]
    src = claude_search.connect()
    rows = src.execute("SELECT id, role, tool, input, text FROM blocks WHERE id > ? ORDER BY id", (last,))
    added = 0
    while batch := rows.fetchmany(5000):
        db.executemany("INSERT INTO fts (rowid, text) VALUES (?, ?)",
                       [(i, claude_search.clean(claude_search.readable(role, tool, text, args))
                         + (" " + args if role == "tool" and args else ""))
                        for i, role, tool, args, text in batch])
        db.commit()
        added += len(batch)
    src.close()
    db.close()
    return added


def query(queries):
    """The MATCH expression: every word but the stopwords, quoted and ORed."""
    return " OR ".join(f'"{w}"' for w in sorted({w.lower() for q in queries for w in WORD.findall(q)} - STOP))


def search(queries, eligible, top):
    """Use the same block selection as vector search, even when session ownership changes."""
    match = query(queries)
    if not match or not FTS.exists() or not eligible.any():
        return []
    db = connect()
    hits = []
    try:
        for (i,) in db.execute("SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts)", (match,)):
            if i < len(eligible) and eligible[i]:
                hits.append(i)
                if len(hits) == top:
                    break
    finally:
        db.close()
    return hits


if __name__ == "__main__":
    print(f"fts: +{update()} blocks")
