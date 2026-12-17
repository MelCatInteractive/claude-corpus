"""Meaning search over Claude Code sessions (corpus/claude.sqlite). Use it through search.py, which other projects
reach through the claude-chat-recall skill; this module isn't an API for them.

    python tools/search.py "debugging a database migration"
    python tools/search.py "Claude admits a mistake" --role reply --after 2026-10-01 --context 2

A search fuses the meaning ranking with BM25 word matches from corpus/claude_fts.sqlite,
then in GPU mode mxbai-rerank-large-v2 rereads the top RERANK hits; the shown score is the reranker's. Searches go
through the warm service via remote(), and in-process without the reranker if it can't be had.

Every role is embedded: user messages, Claude's replies, its thinking, its tool calls (read as
"Bash: <description> | <the real command or main input>"), system notices, and in sub-agents
their briefs (prompt) and later messages (followup). A launching Agent call is read as its
description only: its prompt is embedded once, as the sub-agent's brief. A search covers user,
reply and thinking in main sessions unless --role or --source (main | subagent | all) say otherwise;
sessions.kind tells the two apart.
Each block is cut into overlapping windows of about 1,000 characters, within the model's 512 tokens. A block scores by its best window, and the snippet starts at that window. Windows under 80 characters lose up
to 0.05 of their score, because one-word messages such as "done" or "hey claude" otherwise match almost any
description.

Vectors live in corpus/claude_vectors_1000/part-NNNNN.npz: `ids` (block id, window start, window
end, role code) and `vectors` (float16, unit length). Each update adds parts of about 5,000
windows holding only the new blocks, each written to a temporary name and then renamed, so a part
is either whole or absent.
"""

import json
import os
import re
import sqlite3
from pathlib import Path

import numpy as np

from block_text import readable
from paths import EMBEDDER, GPU, PYTHON, RERANKER, ROOT, model_path

os.environ["HF_HUB_OFFLINE"] = "1"
DB = ROOT / "corpus" / "claude.sqlite"
PARTS = ROOT / "corpus" / "claude_vectors_1000"
# The model every vector was made with; changing it means embedding every row again.
MODEL = f"BAAI/{EMBEDDER}"
BATCH = 256  # windows per GPU batch
QUERY = "Represent this sentence for searching relevant passages: "  # this model's search prefix
ROLES = ("user", "reply", "thinking", "tool", "system", "prompt", "followup")  # role code = position
DEFAULT_ROLES = ROLES[:3]
SIZE, OVERLAP = 1000, 60              # window length and overlap, in characters
PART_ROWS, MAX_PARTS = 5000, 40       # vectors per part; above MAX_PARTS parts they're merged into one
TERMS = re.compile(r'"([^"]+)"|(\S+)')  # words and "quoted phrases" of an exact search
TAGS = re.compile(r"(?s)<(ide_\w+)>.*?</\1>|</?pasted_content[^>]*>")


def clean(text):
    """The words to read or embed: without the IDE note or paste markers a message can carry."""
    return TAGS.sub(" ", text).strip()


def windows(text, size=SIZE, overlap=OVERLAP):
    """(start, end) of overlapping windows covering the text, ending at a line or sentence where possible."""
    if size <= 2 * overlap:
        raise ValueError("Window size must exceed twice the overlap")
    if len(text) <= size:
        return [(0, len(text))]
    out, start = [], 0
    while True:
        end = min(len(text), start + size)
        if end < len(text):
            cut = max(text.rfind("\n", start + size // 2, end), text.rfind(". ", start + size // 2, end))
            if cut > 0:
                end = cut + 1
        out.append((start, end))
        if end >= len(text):
            return out
        start = end - overlap
        space = text.find(" ", start, end)
        if space != -1:
            start = space + 1


def connect():
    return sqlite3.connect(f"{DB.as_uri()}?mode=ro", uri=True, timeout=30)


def parts():
    return sorted(PARTS.glob("part-*.npz"))


def load(names=("ids", "vectors")):
    got = {n: [] for n in names}
    for p in parts():
        with np.load(p) as z:
            for n in names:
                got[n].append(z[n])
    empty = {"ids": np.zeros((0, 4), np.int64), "vectors": np.zeros((0, 384), np.float16)}
    return [np.concatenate(got[n]) if got[n] else empty[n] for n in names]


def save_part(ids, vectors):
    PARTS.mkdir(parents=True, exist_ok=True)
    have = parts()
    n = int(have[-1].stem.split("-")[1]) + 1 if have else 1
    tmp = PARTS / f"part-{n:05d}.tmp"
    with open(tmp, "wb") as f:
        np.savez(f, ids=np.asarray(ids, np.int64), vectors=np.asarray(vectors, np.float16))
    os.replace(tmp, PARTS / f"part-{n:05d}.npz")


CUDA_ARENA = {"arena_extend_strategy": "kSameAsRequested", "gpu_mem_limit": 14 << 30}


def model():
    """The embedding model on the CPU: one short query gains nothing from CUDA's start-up."""
    from fastembed import TextEmbedding
    return TextEmbedding(MODEL, specific_model_path=str(model_path(EMBEDDER)), providers=["CPUExecutionProvider"])


def vectors_of(embedder, texts, batch=BATCH):
    return unit(list(embedder.embed(texts, batch_size=batch)))


def gpu_model():
    """(model, "GPU" or "CPU"): CUDA when it truly starts, else the CPU. onnxruntime lists CUDA even when its
    DLLs can't load, then quietly runs on the CPU, so the session's own provider is what's checked."""
    if not GPU:
        return model(), "CPU"
    try:
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        ort.preload_dlls()  # the CUDA and cuDNN DLLs come from pip packages, which aren't on the DLL path
        from fastembed import TextEmbedding
        # Bound the GPU arena so embedding leaves memory for the reranker.
        m = TextEmbedding(MODEL, specific_model_path=str(model_path(EMBEDDER)),
                          providers=[("CUDAExecutionProvider", CUDA_ARENA)])
        if m.model.model.get_providers()[0] == "CUDAExecutionProvider":
            return m, "GPU"
    except Exception:  # the CPU build has no CUDA provider or preload_dlls; FastEmbed raises for a missing provider
        pass
    return model(), "CPU"


def unit(vectors):
    vectors = np.asarray(vectors, np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def embed_new(progress=None):
    """Embed the rows that have no vectors yet. Returns (blocks, vectors, where) added: where is "GPU" or "CPU". A
    block counts as done once any of its windows is stored, so batches are whole blocks and a part only
    ends between batches: an interrupted run never leaves half a block."""
    (ids,) = load(("ids",))
    done = set(ids[:, 0].tolist())
    db = connect()
    roles = ", ".join(f"'{r}'" for r in ROLES)
    todo = [i for (i,) in db.execute(f"SELECT id FROM blocks WHERE role IN ({roles}) ORDER BY id") if i not in done]
    if not todo:
        db.close()
        return 0, 0, "-"
    embedder, where = gpu_model()
    meta, vecs, added = [], [], 0
    for b in range(0, len(todo), 1000):
        batch = todo[b:b + 1000]
        rows = db.execute(f"SELECT id, role, tool, input, text FROM blocks WHERE id IN ({','.join('?' * len(batch))})",
                          batch)
        texts = []
        for i, role, tool, args, text in rows:
            text = readable(role, tool, text, args)
            for s, e in windows(text):
                meta.append((i, s, e, ROLES.index(role)))
                texts.append(clean(text[s:e]) or text[s:e])
        vecs.extend(vectors_of(embedder, texts))
        if len(meta) >= PART_ROWS or b + 1000 >= len(todo):
            save_part(meta, vecs)
            added += len(meta)
            if progress:
                progress(min(b + 1000, len(todo)), len(todo), added)
            meta, vecs = [], []
    db.close()
    if len(parts()) > MAX_PARTS:
        old = parts()
        save_part(*load())
        for p in old:
            p.unlink()
    return len(todo), added, where


def filters(after=None, before=None, session=None, project=None):
    """SQL for the filters. Dates compare against local time as written (ts_local), so a day
    is the local calendar day on either side of a daylight-saving change."""
    where, args = [], []
    if after:
        after = after.replace(" ", "T")
        where.append("substr(ts_local, 1, ?) >= ?")
        args += [len(after), after]
    if before:
        before = before.replace(" ", "T")
        where.append("substr(ts_local, 1, ?) < ?")
        args += [len(before), before]
    if session:
        where.append("session_id LIKE ?")
        args.append(session + "%")
    if project:
        where.append("project LIKE ?")
        args.append(f"%{project}%")
    return " AND ".join(where), args


def snippet(text, lines=4, chars=400):
    text = re.sub(r"\n\s*\n+", "\n", clean(text) or text)
    rows = text.split("\n")
    out = "\n".join(rows[:lines])
    if len(out) > chars:
        out = out[:chars].rsplit(" ", 1)[0]
    return out + (" ..." if out != text else "")


class ClaudeIndex:
    """The vectors, loaded once and reloaded when an update adds a part."""

    def __init__(self):
        self.embedder, self.seen = None, None

    def refresh(self):
        seen = [(p.name, p.stat().st_size) for p in parts()]
        if seen != self.seen:
            self.ids, vectors = load()
            self.vectors = vectors.astype(np.float32)  # once here, not on every search: numpy's f16 maths is slow
            db = connect()
            sub = {i for (i,) in db.execute("SELECT b.id FROM blocks b JOIN sessions s ON s.session_id = b.session_id "
                                              "WHERE s.kind != 'main'")}
            self.sub = np.isin(self.ids[:, 0], np.fromiter(sub, np.int64, len(sub)))
            ts = dict(db.execute("SELECT id, substr(ts_local, 1, 16) FROM blocks"))
            db.close()
            # Each window's local time, so date filters run here and not as a query per search. Comparing whole
            # strings gives the same answer as comparing their first len(date) characters, as filters() does.
            self.ts = np.array([ts.get(i, "") for i in self.ids[:, 0].tolist()], "U16")
            self.order = np.argsort(self.ids[:, 0], kind="stable")  # a block's windows, found by binary search
            self.sorted_ids = self.ids[self.order, 0]
            self.seen = seen

    def load_reranker(self, name):
        """The named reranker, loaded once. Thread-safe, so the service can load it beside the vectors."""
        import threading
        with self.__dict__.setdefault("reranker_lock", threading.Lock()):
            if getattr(self, "reranker_name", None) != name:
                import torch
                from sentence_transformers import CrossEncoder
                self.reranker = CrossEncoder(str(model_path(name)), device="cuda",
                                             model_kwargs={"torch_dtype": torch.float16})
                self.reranker_name = name
        return self.reranker

    def reranked(self, queries, best, name, db):
        """(best with its first RERANK blocks put in the reranker's order, their relevance). Each block is read as its
        matched window plus CONTEXT characters either side, never whole (some run to 9,000 characters), with who wrote
        it; with several phrasings a block keeps its best score."""
        import torch
        reranker = self.load_reranker(name)
        head = list(best)[:RERANK]
        rows = {r[0]: r[1:] for r in db.execute(f"SELECT id, role, tool, input, text FROM blocks WHERE id IN "
                                                f"({','.join('?' * len(head))})", head)}
        passages = []
        for b in head:
            role, tool, args, text = rows[b]
            text = readable(role, tool, text, args)
            _, s, e = best[b]
            passages.append(f"{SPEAKER[role]}: " + " ".join(clean(text[max(0, s - CONTEXT):e + CONTEXT]).split()))
        scores = np.full(len(head), -np.inf)
        for q in queries:
            # Raw logits: the default sigmoid rounds nearly every good hit to 1.000, hiding how sure the reranker is
            scores = np.maximum(scores, reranker.predict([(q, x) for x in passages], batch_size=16,
                                                              activation_fn=torch.nn.Identity()))
        order = [head[n] for n in np.argsort(-scores, kind="stable")]
        return {b: best[b] for b in order + list(best)[RERANK:]}, dict(zip(head, scores.tolist()))

    def best_window(self, block, scores):
        lo, hi = np.searchsorted(self.sorted_ids, block), np.searchsorted(self.sorted_ids, block, "right")
        w = self.order[lo:hi][int(np.argmax(scores[self.order[lo:hi]]))]
        return float(scores[w]), int(self.ids[w, 1]), int(self.ids[w, 2])

    def search(self, queries, top=10, role=None, after=None, before=None, session=None, project=None, context=0,
               source="main", rerank=None):
        """Fuse semantic and BM25 rankings with reciprocal rank fusion (k=60).
        The optional reranker adds a separate relevance score for the leading hits."""
        self.refresh()
        if not len(self.ids):
            raise SystemExit("No vectors yet. Run tools/update_claude_corpus.py first.")
        self.embedder = self.embedder or model()
        asked = vectors_of(self.embedder, [QUERY + q for q in queries], batch=8).T
        scores = np.empty(len(self.ids), np.float32)
        for s in range(0, len(scores), 200_000):
            scores[s:s + 200_000] = (self.vectors[s:s + 200_000] @ asked).max(axis=1)
        scores -= 0.05 * np.clip(1 - (self.ids[:, 2] - self.ids[:, 1]) / 80, 0, 1)
        roles = role.split(",") if isinstance(role, str) else (role or DEFAULT_ROLES)
        keep = np.isin(self.ids[:, 3], [ROLES.index(r) for r in roles if r in ROLES])
        if source in ("main", "subagent"):
            keep &= self.sub if source == "subagent" else ~self.sub
        if after:
            keep &= self.ts >= after.replace(" ", "T")
        if before:
            keep &= self.ts < before.replace(" ", "T")
        db = connect()
        where, args = filters(None, None, session, project)
        if where:
            allowed = np.fromiter((i for (i,) in db.execute(f"SELECT id FROM blocks WHERE {where}", args)), np.int64)
            keep &= np.isin(self.ids[:, 0], allowed)
        scores[~keep] = -np.inf
        want = max(top * 3 + 20, FUSE, RERANK if rerank else 0)
        best = {}  # block id -> (score, window start, window end), best window first
        k = min(len(scores), want * 8)
        top_windows = np.argpartition(-scores, k - 1)[:k] if k < len(scores) else np.arange(len(scores))
        for v in top_windows[np.argsort(-scores[top_windows])]:
            if scores[v] == -np.inf or len(best) >= want:
                break
            best.setdefault(int(self.ids[v, 0]), (float(scores[v]), int(self.ids[v, 1]), int(self.ids[v, 2])))
        import claude_fts
        eligible = np.zeros(int(self.sorted_ids[-1]) + 1, bool)
        eligible[self.ids[:, 0]] = keep
        words = claude_fts.search(queries, eligible, FUSE)
        fused = {}
        for ranking in (list(best)[:FUSE], words):
            for n, b in enumerate(ranking):
                fused[b] = fused.get(b, 0) + 1 / (60 + n)
        for b in words:
            if b not in best:
                best[b] = self.best_window(b, scores)
        best = {b: best[b] for b in sorted(fused, key=lambda b: -fused[b]) if b in best}
        relevance = {}  # block id -> the reranker's score, for the blocks it reread
        if rerank and best:
            best, relevance = self.reranked(queries, best, rerank, db)
        rows = {r[0]: r for r in db.execute(
            f"SELECT id, session_id, project, ts_local, ts_utc, role, tool, input, text, position FROM blocks WHERE id IN "
            f"({','.join('?' * len(best))})", list(best))}
        hits, same = [], {}
        for i, (score, s, e) in best.items():
            _, sess, proj, ts_local, ts_utc, r, tool, args, text, pos = rows[i]
            text = readable(r, tool, text, args)
            words = " ".join(text.split())
            if words in same:  # the very same words again: list it under the first, don't hide it
                same[words]["same"].append(i)
                continue
            hit = dict(id=i, score=round(score, 3), time=ts_local[:16].replace("T", " "), role=r, kind=tool,
                       session=sess, project=proj, snippet=snippet(text[s:s + 400]), start=s, end=e, length=len(text), same=[])
            if i in relevance:
                hit["relevance"] = round(relevance[i], 3)
            if context:
                hit["before"] = around(db, sess, (ts_utc, pos or 0, i), context, "<", "DESC")[::-1]
                hit["after"] = around(db, sess, (ts_utc, pos or 0, i), context, ">", "ASC")
            same[words] = hit
            hits.append(hit)
            if len(hits) >= top:
                break
        db.close()
        return hits


FUSE = 150    # blocks from each ranking that hybrid fuses
RERANK = 30
CONTEXT = 150  # characters either side of the hit's window that a reranker reads with it
SPEAKER = dict(user="The user", reply="Claude", thinking="Claude, thinking", tool="Claude's tool call",
               system="Notice", prompt="A sub-agent's brief", followup="A message to a sub-agent")


PYTHONW = PYTHON.with_name("pythonw.exe")


def remote(wait=20, **ask):
    """Hits from the warm service for ClaudeIndex.search's arguments, starting it or
    restarting a stale one as needed. None if it can't be had, and then the caller searches in-process."""
    if not GPU:
        return None
    import subprocess
    import time
    import urllib.request

    import search_daemon as sd

    def call(path, body=None, timeout=5):
        tok = sd.TOKEN.read_text(encoding="utf-8").strip() if sd.TOKEN.exists() else ""
        req = urllib.request.Request(f"http://127.0.0.1:{sd.PORT}{path}", method="GET" if body is None else "POST",
                                     data=None if body is None else json.dumps(body).encode("utf-8"),
                                     headers={"X-Token": tok, "Content-Type": "application/json"})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
            return json.loads(r.read())

    def health(timeout=2):
        try:
            return call("/health", timeout=timeout)
        except OSError:
            return None

    try:
        # Windows takes about 2 s to refuse a connection to a closed local port, so with no service lock there's
        # nothing to ask, and while it starts the polls give up after a short wait.
        h = health() if sd.LOCK.exists() else None
        if h and h["signature"] != sd.signature():  # older code or other settings: replace it
            call("/quit", {})
            for _ in range(50):
                if not health():
                    break
                time.sleep(0.2)
            h = None
        started = None
        if not h:
            if not PYTHONW.exists():
                return None
            started = subprocess.Popen([str(PYTHONW), str(Path(sd.__file__))], cwd=ROOT, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True,
                             creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
        deadline = time.time() + wait
        while time.time() < deadline:
            h = health(0.3)
            if h and h.get("ready"):
                return call("/search", ask, timeout=60)["hits"]
            if started and started.poll() is not None:  # it couldn't take the port or the lock: don't wait it out
                return None
            time.sleep(0.2)
    except (OSError, ValueError, KeyError):
        pass
    return None


def stop_service():
    """Ask the warm service to exit, if it's running: the update does this to free the GPU before embedding."""
    import urllib.request

    import search_daemon as sd
    if not GPU or not (sd.TOKEN.exists() and sd.LOCK.exists()):
        return
    req = urllib.request.Request(f"http://127.0.0.1:{sd.PORT}/quit", data=b"{}", method="POST",
                                 headers={"X-Token": sd.TOKEN.read_text(encoding="utf-8").strip()})
    try:
        urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=2).read()
    except OSError:
        pass


def around(db, session, at, k, op, order, chars=160, flat=True):
    """The k blocks before or after `at` (ts_utc, position, id) in a session, in log order. Ids aren't in
    time order, so they only break exact ties."""
    rows = db.execute(f"SELECT id, ts_local, role, tool, input, text FROM blocks WHERE session_id = ? AND "
                      f"(ts_utc, COALESCE(position, 0), id) {op} (?, ?, ?) "
                      f"ORDER BY ts_utc {order}, COALESCE(position, 0) {order}, id {order} LIMIT ?", (session, *at, k))
    text = (lambda t: " ".join(t.split())) if flat else (lambda t: t)
    return [dict(id=r[0], time=r[1][11:16], date=r[1][:10], role=r[2],
                 text=text(clean(readable(r[2], r[3], r[5], r[4], whole=not flat)))[:chars]) for r in rows]


def read(i, earlier=15, later=15, chars=4000):
    """Block i with the blocks before and after it in its session, for search.py --read."""
    db = connect()
    row = db.execute("SELECT b.session_id, b.ts_utc, b.position, b.ts_local, b.role, b.tool, b.input, b.text, s.title, "
                     "s.description, s.project, s.kind FROM blocks b LEFT JOIN sessions s ON s.session_id = b.session_id "
                     "WHERE b.id = ?", (i,)).fetchone()
    if not row:
        db.close()
        return {"title": "", "lines": []}
    session, ts_utc, pos, ts_local, role, tool, args, text, title, description, project, kind = row
    at = (ts_utc, pos or 0, i)
    before = around(db, session, at, earlier, "<", "DESC", chars, flat=False)[::-1]
    after = around(db, session, at, later, ">", "ASC", chars, flat=False)
    db.close()
    hit = dict(id=i, time=ts_local[11:16], date=ts_local[:10], role=role, hit=True,
               text=clean(readable(role, tool, text, args, whole=True))[:chars])
    return dict(title=title or description or project, session=session, project=project, kind=kind,
                lines=before + [hit] + after, more_earlier=len(before) == earlier, more_later=len(after) == later)


def exact(queries, top=40, role=None, after=None, before=None, source="main", session=None, project=None):
    """Blocks holding every word or "phrase" of any one query (any case), newest first. A tool call
    matches on its full input too."""
    wanted = [w for w in ([(a or b).lower() for a, b in TERMS.findall(q)] for q in queries) if w]
    roles = [r for r in (role.split(",") if isinstance(role, str) else (role or DEFAULT_ROLES)) if r in ROLES]
    if not wanted or not roles:
        return []
    pattern = lambda t: "%" + t.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    match = " OR ".join("(" + " AND ".join("(text LIKE ? ESCAPE '\\' OR (role = 'tool' AND input LIKE ? ESCAPE '\\'))"
                                           for _ in w) + ")" for w in wanted)
    sql = (f"SELECT id, session_id, project, ts_local, role, tool, input, text FROM blocks "
           f"WHERE role IN ({','.join('?' * len(roles))}) AND ({match})")
    params = roles + [x for w in wanted for t in w for x in (pattern(t), pattern(t))]
    where, args = filters(after, before, session, project)
    if where:
        sql, params = sql + " AND " + where, params + args
    if source in ("main", "subagent"):
        sql += f" AND session_id {'IN' if source == 'main' else 'NOT IN'} (SELECT session_id FROM sessions WHERE kind = 'main')"
    db = connect()
    rows = db.execute(sql + " ORDER BY ts_utc DESC, position DESC, id DESC LIMIT ?", params + [top * 3 + 20]).fetchall()
    db.close()
    hits, same = [], {}
    for i, session, project, ts_local, r, tool, args_json, text in rows:
        shown = clean(readable(r, tool, text, args_json))
        at = min((shown.lower().find(t) for w in wanted for t in w if t in shown.lower()), default=-1)
        if at < 0 and r == "tool":  # matched inside the call's input
            shown = args_json or ""
            at = min((shown.lower().find(t) for w in wanted for t in w if t in shown.lower()), default=0)
        words = " ".join(shown.split())
        if words in same:  # the very same words again: list it under the first, don't hide it
            same[words]["same"].append(i)
            continue
        start = max(0, at - 120)
        start = shown.find(" ", start) + 1 if start else 0
        hit = dict(id=i, score=None, time=ts_local[:16].replace("T", " "), role=r, kind=tool, session=session,
                   project=project, snippet=snippet(shown[start:start + 400]), start=start,
                   end=min(len(shown), start + 400), length=len(shown), same=[])
        same[words] = hit
        hits.append(hit)
        if len(hits) >= top:
            break
    return hits


def show(hits, brief=False):
    """Compact text for the command line; brief keeps only each hit's first line."""
    out = []
    # Leave unranked hits blank to avoid mixing score scales.
    reranked = any("relevance" in h for h in hits)
    for n, h in enumerate(hits, 1):
        part = f"  (chars {h['start']}-{h['end']} of {h['length']})" if h["length"] > h["end"] - h["start"] else ""
        if reranked:
            score = f"{h['relevance']:.1f}" if "relevance" in h else "-"
        else:
            score = "exact" if h["score"] is None else f"{h['score']:.3f}"
        out.append(f"#{n} {score}  claude:{h['id']}  {h['time']}  {h['role']}  "
                   f"session {h['session'][:8]}  {h['project']}{part}")
        if brief:
            continue
        for c in h.get("before", []):
            out.append(f"     {c['time']} {c['role']:<8} {c['text']}")
        out.append("   > " + h["snippet"].replace("\n", "\n     "))
        for c in h.get("after", []):
            out.append(f"     {c['time']} {c['role']:<8} {c['text']}")
        if h["same"]:
            out.append("     same words also in: " + ", ".join(f"claude:{i}" for i in h["same"]))
        out.append("")
    return "\n".join(out) if out else "no hits"
