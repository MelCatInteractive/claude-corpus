"""Copy Claude Code sessions, and the sub-agents they launched, into corpus/claude.sqlite.

    python tools/build_claude_corpus.py          (tools/update_claude_corpus.py runs this, then embeds)

Reads ~/.claude/projects/<project>/<session>.jsonl (main sessions) and
<project>/<session>/subagents/[workflows/<run>/]agent-<id>.jsonl (sub-agents, with their .meta.json).
Tool outputs are never imported. A log whose size and modified time haven't changed since the last
run is skipped (table log_files); delete its row there to read it again.

Schema (PRAGMA user_version 1; each migration first backs the file up to backups/):

blocks      one row per message, reply, thinking block, tool call or notice. Rows are only ever added: the logs
            expire, so nothing could be rebuilt, and hits are cited as claude:<id>, so an id and its text never
            change. Ids are not in time order; order by ts_utc, then position.
  id, key (<log entry uuid>:<block's place in the entry>), session (the log it was first read from),
  project, ts_utc, ts_local, role, tool, text, input (a tool call's full input, JSON), model, cwd,
  git_branch, entrypoint, prompt_source (user turn-starting messages: typed, sdk, queued,
  suggestion_accepted), queued (user messages: 1 if typed while Claude was working),
  session_id -> sessions (the message's owner, below), message_id -> messages, position (the block's
  place in its message, from 0), tool_use_id (tool calls)
  role:  user       a message the user typed (no tool results, system or interrupted messages, slash commands
                   or task notifications; messages that begin with a paste or an IDE note are kept)
         reply     text Claude wrote back; a sub-agent's last reply is its report
         thinking  Claude's thinking, where the log kept its text
         tool      a tool call, shown with its description and main input; the full input is in `input`
         system    a notice: a safeguard stopping a response, an interruption, a compaction and its
                   summary, an away summary. `tool` holds the kind of notice.
         prompt    a sub-agent's brief (the launching Agent call's prompt, as the sub-agent received it)
         followup  a later message to a running sub-agent from the agent that launched it

messages    one row per API message (assistant), or per message or notice in a log (user, system).
  message_id ("msg_..." from the API, or log:<entry uuid>), session_id (owner), role (user | assistant |
  system), ts_utc, ts_local, model, input_tokens, cache_creation_tokens, cache_read_tokens,
  output_tokens (the largest seen: usage grows while a reply streams), advisor_model,
  advisor_input_tokens (with its cache reads and writes), advisor_output_tokens (the advisor's own
  tokens, from usage.iterations, not part of the counts before them), flag (synthetic | api_error:
  leave these out of token totals), usage (the JSON as logged).
  A message can appear in several logs: a continued session copies the old one and a fork shares
  its parent's. Its owner is fixed by rule: a session that isn't a fork, then one that isn't a
  continuation, then the one that started first, then the lowest id. blocks.session_id follows it.

sessions    one row per main session or sub-agent.
  session_id (main: the log's file name; sub-agent: its agentId), kind (main | subagent | workflow),
  parent_session_id (the session or sub-agent that launched it), tool_use_id and parent_block_id
  (the launching tool call: .meta.json's toolUseId, or the call whose result names the agent or the
  workflow run), continued_from (the session this one continues), agent_type, description,
  workflow_id, workflow_phase, is_fork, meta (.meta.json as written), title (user title, else the AI
  title), project, cwd, model, version (Claude Code), started_at, ended_at (UTC), turn_ms, turns
  (from turn_duration notices; a continued session's include the turns it copied).

log_files   path (under ~/.claude/projects), session_id, size, mtime, user_count: what the last run read.
main_blocks view: the blocks of main sessions.
"""

import json
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime

from block_text import readable
from paths import PROJECTS as LOGS, ROOT, bind_profile, project_files
OUT = ROOT / "corpus" / "claude.sqlite"
BACKUPS = ROOT / "backups"
SKIP_PREFIXES = ("<", "This session is being continued", "Base directory", "[SYSTEM")
KEEP_PREFIXES = ("<pasted_content", "<ide_")  # user text behind a paste or an IDE note
RELAYED = "sent a message while you were working"  # how a message reaches a running sub-agent
DETAIL = ("input", "model", "cwd", "git_branch", "entrypoint", "prompt_source", "queued",
          "message_id", "position", "tool_use_id")
USAGE = ("input_tokens", "cache_creation_tokens", "cache_read_tokens", "output_tokens",
         "advisor_model", "advisor_input_tokens", "advisor_output_tokens", "usage")
BATCH = 2000  # rows per write, so other readers wait at most a moment


def local(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone().isoformat(timespec="seconds")


def text_of(content):
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return content or ""


def message_id(entry):
    return (entry.get("message") or {}).get("id") or f"log:{entry.get('uuid')}"


def blocks_of(entry, sub=False):
    """The blocks worth keeping in one log entry, as dicts (role, tool, text and DETAIL columns).

    In a main log the kept blocks and their order decide each row's key: don't change what an
    entry that already gives rows gives. sub: the entry is from a sub-agent's transcript."""
    kind = entry.get("type")
    message = entry.get("message") or {}
    content = message.get("content")
    side_ok = sub or not entry.get("isSidechain")
    where = dict(cwd=entry.get("cwd"), git_branch=entry.get("gitBranch"), entrypoint=entry.get("entrypoint"),
                 message_id=message_id(entry))
    if kind == "attachment":
        # a message the user typed while Claude was still working
        a = entry.get("attachment") or {}
        if a.get("type") != "queued_command" or (a.get("origin") or {}).get("kind") != "human":
            return []
        p = a.get("prompt", "")
        text = (text_of(p) if isinstance(p, list) else str(p)).strip()
        return [dict(role="user", text=text, queued=1, **where)] if text else []
    if kind == "user" and not entry.get("isMeta") and side_ok:
        if isinstance(content, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            return []
        text = text_of(content).strip()
        if "[Request interrupted" in text:
            return [dict(role="system", tool="interrupted", text=text, **where)]
        if text.startswith("This session is being continued"):
            return [dict(role="system", tool="compact_summary", text=text, **where)]
        if sub and text.startswith("<system-reminder") and RELAYED in text:
            return [dict(role="user", text=text, **where)]  # becomes a followup
        if not text or (text.startswith(SKIP_PREFIXES) and not text.startswith(KEEP_PREFIXES)):
            return []
        source = entry.get("promptSource")
        return [dict(role="user", text=text, prompt_source=source, queued=int(source == "queued"), **where)]
    if kind == "assistant" and side_ok and isinstance(content, list):
        detail = dict(where, model=message.get("model"))
        out = []
        for b in content:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text" and b.get("text", "").strip():
                out.append(dict(role="reply", text=b["text"].strip(), **detail))
            elif b.get("type") == "thinking" and len((b.get("thinking") or "").strip()) > 20:
                out.append(dict(role="thinking", text=b["thinking"].strip(), **detail))
            elif b.get("type") == "tool_use":
                tool = b.get("name") or "unknown"
                args = json.dumps(b.get("input") or {}, ensure_ascii=False)
                out.append(dict(role="tool", tool=tool, text=readable("tool", tool, "", args),
                                tool_use_id=b.get("id"), input=args, **detail))
        return out
    if kind == "system" and side_ok and entry.get("subtype") != "local_command":
        # a notice shown in the session; local_command is a slash command's output
        text = entry.get("content")
        if isinstance(text, str) and text.strip():
            return [dict(role="system", tool=entry.get("subtype"), text=text.strip(), **where)]
    return []


def why_skipped(entry):
    """For the coverage count: why a user entry in a main log gave no row."""
    content = (entry.get("message") or {}).get("content")
    if entry.get("isMeta") or entry.get("isSidechain"):
        return "system"
    if isinstance(content, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
        return "tool result"
    text = text_of(content).strip()
    if not text:
        return "image only"
    if text.startswith("<"):
        return "slash command or notification"
    return "skill text"


def note_usage(entry, msgs):
    """Merge an assistant entry's usage into its message; the largest counts win (usage grows while streaming)."""
    message = entry.get("message") or {}
    u = message.get("usage") or {}
    m = msgs.setdefault(message_id(entry), dict(role="assistant", ts_utc=entry["timestamp"]))
    m["role"] = "assistant"
    m["ts_utc"] = min(m["ts_utc"], entry["timestamp"])
    m["model"] = m.get("model") or message.get("model")
    if message.get("model") == "<synthetic>":
        m["flag"] = "synthetic"
    elif entry.get("isApiErrorMessage"):
        m["flag"] = "api_error"
    if u and (u.get("output_tokens") or 0) >= (m.get("output_tokens") or -1):
        advisors = [i for i in u.get("iterations") or [] if isinstance(i, dict) and i.get("type") == "advisor_message"]
        m.update(input_tokens=u.get("input_tokens"), cache_creation_tokens=u.get("cache_creation_input_tokens"),
                 cache_read_tokens=u.get("cache_read_input_tokens"), output_tokens=u.get("output_tokens"),
                 usage=json.dumps(u), advisor_model=advisors[0].get("model") if advisors else None,
                 advisor_input_tokens=sum((i.get("input_tokens") or 0) + (i.get("cache_creation_input_tokens") or 0)
                                          + (i.get("cache_read_input_tokens") or 0) for i in advisors) if advisors else None,
                 advisor_output_tokens=sum(i.get("output_tokens") or 0 for i in advisors) if advisors else None)


def note_links(entry, agent_calls, workflow_calls):
    """A tool result naming a sub-agent (agentId) or a workflow run (wf_...) ties it to that call."""
    result = entry.get("toolUseResult")
    for b in entry["message"]["content"]:
        if not isinstance(b, dict) or b.get("type") != "tool_result":
            continue
        tid, text = b.get("tool_use_id"), json.dumps(b.get("content"))
        if isinstance(result, dict) and result.get("agentId"):
            agent_calls.setdefault(str(result["agentId"]), tid)
        for aid in re.findall(r"agentId: (a[0-9a-f]+)", text):
            agent_calls.setdefault(aid, tid)
        for wf in re.findall(r"\b(wf_[0-9a-f]{8}-[0-9a-f]{3})\b", text):
            workflow_calls.setdefault(wf, tid)


def migrate_1(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS blocks (
            id INTEGER PRIMARY KEY, key TEXT UNIQUE, session TEXT, project TEXT,
            ts_utc TEXT, ts_local TEXT, role TEXT, tool TEXT, text TEXT,
            input TEXT, model TEXT, cwd TEXT, git_branch TEXT, entrypoint TEXT, prompt_source TEXT,
            queued INTEGER, session_id TEXT, message_id TEXT, position INTEGER, tool_use_id TEXT);
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY, kind TEXT NOT NULL, parent_session_id TEXT, tool_use_id TEXT,
            parent_block_id INTEGER REFERENCES blocks(id), continued_from TEXT, agent_type TEXT,
            description TEXT, workflow_id TEXT, workflow_phase TEXT, is_fork INTEGER, meta TEXT, title TEXT,
            project TEXT, cwd TEXT, model TEXT, version TEXT, started_at TEXT, ended_at TEXT,
            turn_ms INTEGER, turns INTEGER);
        CREATE TABLE IF NOT EXISTS messages (
            message_id TEXT PRIMARY KEY, session_id TEXT REFERENCES sessions(session_id), role TEXT,
            ts_utc TEXT, ts_local TEXT, model TEXT, input_tokens INTEGER, cache_creation_tokens INTEGER,
            cache_read_tokens INTEGER, output_tokens INTEGER, advisor_model TEXT, advisor_input_tokens INTEGER,
            advisor_output_tokens INTEGER, flag TEXT, usage TEXT);
        CREATE TABLE IF NOT EXISTS log_files (
            path TEXT PRIMARY KEY, session_id TEXT, size INTEGER, mtime REAL, user_count INTEGER);
        CREATE INDEX IF NOT EXISTS blocks_session ON blocks (session, ts_utc);
        CREATE INDEX IF NOT EXISTS blocks_message ON blocks (message_id);
        CREATE INDEX IF NOT EXISTS blocks_session_id ON blocks (session_id, position);
        CREATE INDEX IF NOT EXISTS blocks_tool_use ON blocks (tool_use_id);
        CREATE INDEX IF NOT EXISTS messages_session ON messages (session_id, ts_utc);
        CREATE INDEX IF NOT EXISTS sessions_parent ON sessions (parent_session_id);
        CREATE VIEW IF NOT EXISTS main_blocks AS
            SELECT blocks.* FROM blocks JOIN sessions ON sessions.session_id = blocks.session_id
            WHERE sessions.kind = 'main';
    """)


MIGRATIONS = {1: migrate_1}


def connect():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(OUT, timeout=60)
    version = db.execute("PRAGMA user_version").fetchone()[0]
    for v in sorted(n for n in MIGRATIONS if n > version):
        if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'blocks'").fetchone():
            BACKUPS.mkdir(exist_ok=True)
            copy = sqlite3.connect(BACKUPS / f"claude-{datetime.now():%Y-%m-%d-%H%M}-before-v{v}.sqlite")
            db.backup(copy)
            copy.close()
        MIGRATIONS[v](db)
        db.execute(f"PRAGMA user_version = {v}")
        db.commit()
    if db.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
        db.execute("PRAGMA journal_mode = WAL")  # readers never wait for a write
    return db


def log_files():
    """(path, session_id, kind, parent session, meta) for every main and sub-agent log."""
    for log in project_files():
        if log.suffix != ".jsonl":
            continue
        parts = log.relative_to(LOGS).parts
        if len(parts) == 2:
            yield log, log.stem, "main", None, {}
            continue
        if len(parts) < 4 or parts[2] != "subagents":
            continue
        meta_file = log.with_name(log.stem + ".meta.json")
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file(follow_symlinks=False) else {}
        except ValueError:
            meta = {}
        kind = "workflow" if "workflows" in parts[3:-1] else "subagent"
        yield log, log.stem.removeprefix("agent-"), kind, parts[1], meta if isinstance(meta, dict) else {}


def read_log(log, sid, kind, parent, meta, run):
    """Read one log into the run's collections; returns (sessions row, user messages in it, blocks kept)."""
    project = log.relative_to(LOGS).parts[0]
    s = dict(session_id=sid, kind=kind, parent_session_id=meta.get("parentAgentId") or parent,
             tool_use_id=meta.get("toolUseId"), agent_type=meta.get("agentType"), description=meta.get("description"),
             workflow_id=log.parent.name if kind == "workflow" else None, workflow_phase=meta.get("workflowPhase"),
             is_fork=int(bool(meta.get("isFork"))) if meta else None, meta=json.dumps(meta) if meta else None,
             title=None, project=project, cwd=None, model=meta.get("model"), version=None, started_at=None,
             ended_at=None, turn_ms=0, turns=0)
    titles, position, briefed, user, kept = {}, Counter(), False, 0, 0
    with open(log, encoding="utf-8") as fh:
        for line in fh:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if not isinstance(entry, dict):
                continue
            t, ts, uuid = entry.get("type"), entry.get("timestamp"), entry.get("uuid")
            if t == "continued-in" and entry.get("continuedInSessionId"):
                run["continued"][entry["continuedInSessionId"]] = entry.get("sessionId")
            elif t in ("ai-title", "custom-title"):
                titles[t] = entry.get("customTitle") or entry.get("aiTitle")
            elif t == "system" and entry.get("subtype") == "turn_duration":
                s["turn_ms"] += int(entry.get("durationMs") or 0)
                s["turns"] += 1
            if not ts or not uuid:
                continue
            s["started_at"] = min(s["started_at"] or ts, ts)
            s["ended_at"] = max(s["ended_at"] or ts, ts)
            s["cwd"] = s["cwd"] or entry.get("cwd")
            s["version"] = entry.get("version") or s["version"]
            if t == "user" and isinstance((entry.get("message") or {}).get("content"), list):
                note_links(entry, run["agent_calls"], run["workflow_calls"])
            if t == "assistant":
                note_usage(entry, run["msgs"])
                run["occurs"][message_id(entry)].add(sid)
                s["model"] = s["model"] or (entry.get("message") or {}).get("model")
            blocks = blocks_of(entry, sub=kind != "main")
            if not blocks and t == "user" and kind == "main":
                run["skipped"][why_skipped(entry)] += 1
            for n, b in enumerate(blocks):
                key, mid = f"{uuid}:{n}", b["message_id"]
                kept += 1
                if kind != "main" and b["role"] == "user":
                    b["role"] = "followup" if briefed else "prompt"
                    briefed = True
                b["position"] = position[mid]
                position[mid] += 1
                run["occurs"][mid].add(sid)
                run["msgs"].setdefault(mid, dict(role="system" if b["role"] == "system" else "user", ts_utc=ts))
                if b["role"] == "user":
                    user += 1
                    run["user"][key] = (sid, local(ts)[:10])
                if key not in run["filled"]:
                    run["filled"][key] = True
                    run["new"].append((ts, sid, n, key, project, b))
                    continue
                run["recheck"][key] = b["text"]
                if not run["filled"][key]:
                    run["filled"][key] = True
                    run["fill"].append((*(b.get(col) for col in DETAIL), key))
    s["title"] = titles.get("custom-title") or titles.get("ai-title")
    return s, user, kept


def update(progress=None):
    """Read new and changed logs: add blocks, fill in missing details, refresh sessions and messages. Returns counts.
    progress, if given, has stage(name) and step(done, total): the update's Progress."""
    bind_profile()
    db = connect()
    known_files = {p: (size, mtime) for p, size, mtime in db.execute("SELECT path, size, mtime FROM log_files")}
    run = dict(filled=dict(db.execute("SELECT key, message_id IS NOT NULL FROM blocks")), new=[], fill=[], recheck={},
               msgs={}, occurs=defaultdict(set), continued={}, agent_calls={}, workflow_calls={}, user={},
               skipped=Counter())
    c, sessions, files_read, changed = Counter(), {}, [], []
    for log, sid, kind, parent, meta in log_files():
        c["logs_" + kind] += 1
        try:
            stat = log.stat()
        except FileNotFoundError:
            continue
        rel = str(log.relative_to(LOGS))
        if known_files.get(rel) != (stat.st_size, stat.st_mtime):
            changed.append((log, sid, kind, parent, meta, rel, stat))
    for n, (log, sid, kind, parent, meta, rel, stat) in enumerate(changed, 1):
        try:
            sessions[sid], user, kept = read_log(log, sid, kind, parent, meta, run)
        except FileNotFoundError:
            continue
        files_read.append((rel, sid, stat.st_size, stat.st_mtime, user))
        c["read_" + kind] += 1
        c["empty_logs"] += kind == "main" and not kept
        if progress:
            progress.step(n, len(changed))
    if progress:
        progress.stage("saving")

    # sessions first, since they decide which session owns a message
    if sessions:
        cols = list(next(iter(sessions.values())))
        links = ("tool_use_id", "continued_from")
        db.executemany(f"INSERT INTO sessions ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
                       f"ON CONFLICT(session_id) DO UPDATE SET "
                       + ", ".join(f"{k} = COALESCE(excluded.{k}, {k})" if k in links else f"{k} = excluded.{k}"
                                   for k in cols if k != "session_id"),
                       [tuple(s[k] for k in cols) for s in sessions.values()])
    db.executemany("UPDATE sessions SET continued_from = ? WHERE session_id = ?",
                   [(old, new) for new, old in run["continued"].items()])
    db.commit()
    rank = {sid: (fork or 0, cont is not None, start or "", sid) for sid, fork, cont, start in
            db.execute("SELECT session_id, is_fork, continued_from, started_at FROM sessions")}

    owner, msgs = {}, run["msgs"]
    ids = list(msgs)
    for i in range(0, len(ids), 900):
        part = ids[i:i + 900]
        for row in db.execute(f"SELECT message_id, session_id, ts_utc, model, flag, {', '.join(USAGE)} FROM messages "
                              f"WHERE message_id IN ({','.join('?' * len(part))})", part):
            m = msgs[row[0]]
            run["occurs"][row[0]].add(row[1])
            m["ts_utc"], m["model"], m["flag"] = min(m["ts_utc"], row[2]), m.get("model") or row[3], m.get("flag") or row[4]
            if row[8] is not None and (m.get("output_tokens") or -1) < row[8]:
                m.update(zip(USAGE, row[5:]))
    for mid in msgs:
        owner[mid] = min((x for x in run["occurs"][mid] if x), key=lambda x: rank.get(x, (1, True, "", x)), default=None)
    rows = [(mid, owner[mid], m["role"], m["ts_utc"], local(m["ts_utc"]), m.get("model"),
             *(m.get(k) for k in USAGE[:-1]), m.get("flag"), m.get("usage")) for mid, m in msgs.items()]
    for i in range(0, len(rows), BATCH):
        db.executemany(f"INSERT OR REPLACE INTO messages VALUES ({', '.join('?' * 15)})", rows[i:i + BATCH])
        db.commit()

    new = sorted(run["new"], key=lambda r: (r[0], r[1], r[2]))
    insert = [(k, sid, p, ts, local(ts), b["role"], b.get("tool"), b["text"], *(b.get(col) for col in DETAIL),
               owner.get(b["message_id"]) or sid) for ts, sid, _, k, p, b in new]
    sql = (f"INSERT INTO blocks (key, session, project, ts_utc, ts_local, role, tool, text, {', '.join(DETAIL)}, "
           f"session_id) VALUES ({', '.join('?' * (9 + len(DETAIL)))})")
    for i in range(0, len(insert), BATCH):
        db.executemany(sql, insert[i:i + BATCH])
        db.commit()
    setting = ", ".join(f"{col} = ?" for col in DETAIL)
    for i in range(0, len(run["fill"]), BATCH):
        db.executemany(f"UPDATE blocks SET {setting} WHERE key = ?", run["fill"][i:i + BATCH])
        db.commit()
    moves = [(sid, mid, sid) for mid, sid in owner.items() if sid]
    for i in range(0, len(moves), BATCH):
        db.executemany("UPDATE blocks SET session_id = ? WHERE message_id = ? AND session_id IS NOT ?", moves[i:i + BATCH])
        db.commit()
    db.execute("UPDATE blocks SET session_id = session WHERE session_id IS NULL")  # rows whose logs are gone
    db.execute("""INSERT OR IGNORE INTO sessions (session_id, kind, project, started_at, ended_at)
                  SELECT session, 'main', project, MIN(ts_utc), MAX(ts_utc) FROM blocks GROUP BY session""")

    db.executemany("""UPDATE sessions SET tool_use_id = ? WHERE session_id = ? AND tool_use_id IS NULL
                      AND EXISTS (SELECT 1 FROM blocks WHERE tool_use_id = ? AND tool IN ('Agent', 'Task'))""",
                   [(tid, aid, tid) for aid, tid in run["agent_calls"].items()])
    db.executemany("""UPDATE sessions SET tool_use_id = ? WHERE workflow_id = ? AND tool_use_id IS NULL
                      AND EXISTS (SELECT 1 FROM blocks WHERE tool_use_id = ? AND tool = 'Workflow')""",
                   [(tid, wf, tid) for wf, tid in run["workflow_calls"].items()])
    db.execute("""UPDATE sessions SET parent_block_id = (SELECT id FROM blocks WHERE blocks.tool_use_id = sessions.tool_use_id)
                  WHERE parent_block_id IS NULL AND tool_use_id IS NOT NULL""")
    db.executemany("INSERT OR REPLACE INTO log_files VALUES (?, ?, ?, ?, ?)", files_read)
    db.commit()

    keys = list(run["recheck"])
    for i in range(0, len(keys), 900):
        part = keys[i:i + 900]
        for key, text in db.execute(f"SELECT key, text FROM blocks WHERE key IN ({','.join('?' * len(part))})", part):
            c["rechecked"] += 1
            c["differ"] += text != run["recheck"][key]
    in_db = {k for (k,) in db.execute("SELECT key FROM blocks WHERE role = 'user'")}
    missing = [v for k, v in run["user"].items() if k not in in_db]
    c.update(added=len(insert), filled=len(run["fill"]), user_logs=len(run["user"]), user_missing=len(missing),
             missing_sessions=len({s for s, _ in missing}), missing_days=len({d for _, d in missing}),
             rows=db.execute("SELECT count(*) FROM blocks").fetchone()[0])
    for kind, total, linked in db.execute("SELECT kind, count(*), count(parent_block_id) FROM sessions GROUP BY kind"):
        c[f"sessions_{kind}"], c[f"linked_{kind}"] = total, linked
    db.close()
    c["skipped"] = dict(run["skipped"])
    return c


def main():
    c = update()
    print(f"added {c['added']} rows, filled in details on {c['filled']}; {c['rows']} rows in {OUT.name}")


if __name__ == "__main__":
    main()
