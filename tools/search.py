"""Search Claude Code sessions, list them, or read one in context.

    tools/search.py "debugging a database migration"
    tools/search.py "Claude admits a mistake" --role reply --since 2026-10-01 --context 2
    tools/search.py --each "GPU embedding" "the update was slow" --since 7d
    tools/search.py --exact "wal_checkpoint" --role tool --project example
    tools/search.py --sessions example --since 2026-10-20
    tools/search.py --read claude:123 124 --earlier 5 --later 20

A search is by meaning unless --exact (every word or "quoted phrase", any case). It covers user messages,
Claude's replies and its thinking in main sessions unless --role or --source say otherwise. Several
descriptions in one search score each block by the best of them; with --each, each one is its own search.
Each hit shows its id (claude:<id>); --brief shows only that line per hit; --read prints that block with the blocks around it in its session.

--sessions lists sessions, newest first: when each started, its project, how many turns, its id, its
title, and its first message with that message's id, so --read <id> --earlier 0 reads it from the
start. Words given with --sessions must all appear in the title, the project or the first message.

Exit codes: 0 something found, 1 nothing found, 2 bad input. Results go to stdout, messages to stderr.
"""

import argparse
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_search  # noqa: E402
from paths import check_profile

NAME = "[claude-chat-recall]"
CHARS = 2000   # a block read with --read is cut here unless --full
CAP = 12000    # all of one --read's output, unless --full: past this, Claude Code's context pays for every call after
MODES = {  # which options each mode takes; anything else is refused with this list
    "search": "--role --source --since/--after --until/--before --session --project --context --top --each --per-session "
              "--brief",
    "exact": "--role --source --since/--after --until/--before --session --project --top --each --per-session --brief",
    "sessions": "--source --since/--after --until/--before --project --top",
    "read": "--earlier --later --full",
}
EXAMPLE = {
    "search": '"the update was slow" --role user,reply --since 7d',
    "exact": '--exact "example.js" --role tool',
    "sessions": "--sessions corpus --since 2026-12-01",
    "read": "--read claude:123 --earlier 5 --later 10",
}


def fail(message, mode=None):
    sys.stdout.flush()  # keep messages in place among results
    hint = f"; {mode} takes: {MODES[mode]}; e.g. {EXAMPLE[mode]}" if mode else ""
    print(f"{NAME} {message}{hint}", file=sys.stderr)
    sys.exit(2)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        fail(message.replace("unrecognized arguments", "unknown option"), getattr(self, "mode", None))


def block_id(value):
    value = value.strip().removeprefix("claude:")
    if not value.isdecimal() or len(value) > 19 or not 0 < int(value) < 2**63:
        raise argparse.ArgumentTypeError(f"not a block id: {value!r} (use 123 or claude:123)")
    return int(value)


def when(value):
    """A local date or time as written (2026-10-04, 2026-10-04T14:00), or relative: 7d, 2w, today, yesterday."""
    if value is None:
        return None
    v = value.strip().lower()
    today = date.today()
    if v in ("today", "yesterday"):
        return str(today - timedelta(days=v == "yesterday"))
    m = re.fullmatch(r"(\d+)\s*([dw])", v)
    if m:
        return str(today - timedelta(days=int(m.group(1)) * (7 if m.group(2) == "w" else 1)))
    if not re.fullmatch(r"\d{4}(-\d{2}(-\d{2}([ t]\d{2}(:\d{2})?)?)?)?", v):  # v is lowercased: T is t here
        raise argparse.ArgumentTypeError(f"not a date: {value!r} (use 2026-10-04, 2026-10-04T14:00, 7d, 2w or yesterday)")
    return v.replace(" ", "T").replace("t", "T")


def local(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone().isoformat(timespec="minutes")


def sessions(words, top, after, before, project, source):
    """Sessions newest first, each with its first message (user, or a sub-agent's brief)."""
    db = claude_search.connect()
    kinds = {"main": ("main",), "subagent": ("subagent", "workflow"), "all": ("main", "subagent", "workflow")}[source]
    rows = db.execute(f"SELECT session_id, kind, title, description, agent_type, project, cwd, started_at, turns "
                      f"FROM sessions WHERE kind IN ({','.join('?' * len(kinds))}) AND started_at IS NOT NULL "
                      f"ORDER BY started_at DESC", kinds).fetchall()
    first = {}
    for sid, i, text in db.execute("SELECT session_id, id, text FROM blocks WHERE role IN ('user', 'prompt') "
                                   "ORDER BY ts_utc DESC, COALESCE(position, 0) DESC, id DESC"):
        first[sid] = (i, text)  # read newest first, so the earliest one is kept
    db.close()
    words = [w.lower() for w in words]
    found, listed, more = [], 0, False
    for sid, kind, title, description, agent_type, proj, cwd, started, turns in rows:
        start = local(started)
        if (after and start[:len(after)] < after) or (before and start[:len(before)] >= before):
            continue
        if project and project.lower() not in f"{proj} {cwd}".lower():
            continue
        i, text = first.get(sid, (None, ""))
        text = claude_search.clean(text or "")
        name = title or description or ""
        if not all(w in f"{name} {proj} {cwd} {text}".lower() for w in words):
            continue
        if listed >= top:
            more = True
            break
        what = f"{turns} turns" if kind == "main" else (agent_type or kind)
        found.append(f"{start[:16].replace('T', ' ')}  {proj}  {what}  {sid[:8]}  {name or '(no title)'}")
        if i is not None:
            found.append(f"    claude:{i}  " + " ".join(text.split())[:160])
        listed += 1
    return found, more


def per_session(hits, top):
    seen, kept = set(), []
    for h in hits:
        if h["session"] not in seen:
            seen.add(h["session"])
            kept.append(h)
    return kept[:top]


def footer(shown, more, args):
    if not shown:
        return
    tail = f"{shown} shown"
    if more:
        tail += f"; more with --top {shown * 2}, or narrow with --since/--project/--role"
    dates = ", ".join(f"{k} {v}" for k, v in (("since", args.after), ("until", args.before)) if v)
    print(f"({tail}{'; ' + dates if dates else ''})")


def nothing(args, mode):
    sys.stdout.flush()
    applied = ", ".join(f"--{k} {v}" for k, v in (("role", args.role), ("since", args.after), ("until", args.before),
                                                  ("session", args.session), ("project", args.project)) if v)
    nxt = {"search": "a shorter or broader description, or --exact for a name or path",
           "exact": "fewer words, or a meaning search in plain words",
           "sessions": "fewer words or a wider date range"}[mode]
    print(f"{NAME} nothing found" + (f" with {applied}" if applied else "") + f"; try {nxt}"
          + ("; or drop a filter" if applied else ""), file=sys.stderr)


def read(args):
    """Each asked-for block with the blocks around it. Past the cap, the asked-for block is always shown and the
    context fills outward from it, nearest first, so a long run of earlier blocks can't crowd it out."""
    budget = CAP // len(args.read)
    out, cut = [], False
    for i in args.read:
        got = claude_search.read(i, args.earlier, args.later, chars=10**9 if args.full else CHARS + 1)
        if not got["lines"]:
            sys.stdout.flush()
            print(f"{NAME} no block claude:{i}", file=sys.stderr)
            continue
        shown = []
        for line in got["lines"]:
            text = line["text"]
            if len(text) > CHARS and not args.full:
                text = text[:CHARS] + " ... (cut; --full for the rest)"
            shown.append(f"{'>' if line.get('hit') else ' '} {line['date']} {line['time']}  claude:{line['id']}  "
                         f"{line['role']}\n    " + text.replace("\n", "\n    "))
        at = next(n for n, line in enumerate(got["lines"]) if line.get("hit"))
        keep, used, lo, hi = {at}, len(shown[at]), at - 1, at + 1
        while not args.full and (lo >= 0 or hi < len(shown)):
            for n in (hi, lo):
                if 0 <= n < len(shown) and n not in keep:
                    if used + len(shown[n]) > budget:
                        cut = True
                        lo, hi = -1, len(shown)
                        break
                    keep.add(n)
                    used += len(shown[n])
            lo, hi = lo - 1, hi + 1
        if args.full:
            keep = set(range(len(shown)))
        if out:
            out.append("---")
        out.append(f"{got['title']}  ({got['kind']}, session {got['session']}, {got['project']})")
        out.extend(shown[n] for n in sorted(keep))
    if out:
        print("\n".join(out))
    if cut:
        print(f"(context trimmed to {CAP:,} characters around the asked-for blocks; ask for fewer with --earlier/--later "
              f"or fewer ids, or --full for all)")
    return any(line != "---" for line in out)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    p = Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("queries", nargs="*", help="what to look for, in plain words")
    p.add_argument("--exact", action="store_true", help="match words and \"phrases\" instead of meaning")
    p.add_argument("--sessions", action="store_true", help="list sessions, newest first; words given must all "
                                                           "appear in the title, project or first message")
    p.add_argument("--read", type=block_id, nargs="+", metavar="ID", help="print each block with the blocks around it "
                                                                          "(123 or claude:123)")
    p.add_argument("--earlier", type=int, help="with --read: blocks before it (default 10)")
    p.add_argument("--later", type=int, help="with --read: blocks after it (default 10)")
    p.add_argument("--full", action="store_true", help=f"with --read: whole blocks, no {CHARS:,}-character cut "
                                                       f"and no {CAP:,}-character cap")
    p.add_argument("--top", type=int, help="how many hits (default 10) or sessions (default 20)")
    p.add_argument("--role", help="user, reply, thinking, tool, system, prompt or followup, several with commas "
                                  "(default user,reply,thinking)")
    p.add_argument("--source", choices=["main", "subagent", "all"], help="main sessions (default), sub-agents, or all")
    p.add_argument("--after", "--since", dest="after", type=when,
                   help="on or after this local date or time: 2026-10-04, 2026-10-04T14:00, 7d, 2w, yesterday")
    p.add_argument("--before", "--until", dest="before", type=when, help="before this local date or time")
    p.add_argument("--session", help="only this session (its id, or the start of it)")
    p.add_argument("--project", help="only projects whose path contains this")
    p.add_argument("--context", type=int, metavar="K", help="show the K blocks before and after each hit; "
                                                            "meaning search only")
    p.add_argument("--each", action="store_true", help="run each query as its own search, in one call")
    p.add_argument("--per-session", action="store_true", help="the best hit from each session")
    p.add_argument("--brief", action="store_true", help="one line per hit, without its text: an overview of many")
    raw = sys.argv[1:]
    p.mode = ("read" if "--read" in raw else "sessions" if "--sessions" in raw else
              "exact" if "--exact" in raw else "search")
    args = p.parse_args()
    if args.top is not None and args.top < 1:
        fail("--top must be positive")
    if any(n is not None and n < 0 for n in (args.earlier, args.later, args.context)):
        fail("Context counts cannot be negative")
    check_profile()
    if not claude_search.DB.is_file():
        fail("No archive yet. Run tools/update_claude_corpus.py first.")
    mode = p.mode
    given = {k for k, v in vars(args).items() if v not in (None, False, [])} - {"queries", "exact", "sessions", "read"}
    flag = {"after": "--since", "before": "--until", "per_session": "--per-session"}
    allowed = {flag.get(k, f"--{k}") for k in given if any(o in MODES[mode].split() or o in MODES[mode]
                                                          for o in [flag.get(k, f"--{k}")])}
    stray = sorted(flag.get(k, f"--{k}") for k in given)
    stray = [o for o in stray if o not in allowed]
    if stray:
        fail(f"{', '.join(stray)} doesn't work with {mode}", mode)
    if args.role and not set(args.role.split(",")) <= set(claude_search.ROLES):
        fail("--role takes " + ", ".join(claude_search.ROLES) + ", separated by commas", mode)
    source = args.source or "main"

    if mode == "read":
        if args.queries:
            fail(f"--read takes ids only, not {' '.join(args.queries)!r}", mode)
        args.earlier = 10 if args.earlier is None else args.earlier
        args.later = 10 if args.later is None else args.later
        sys.exit(0 if read(args) else 1)
    if mode == "sessions":
        found, more = sessions(args.queries, args.top or 20, args.after, args.before, args.project, source)
        if not found:
            nothing(args, mode)
            sys.exit(1)
        print("\n".join(found))
        footer(sum(1 for line in found if not line.startswith("    ")), more, args)
        return
    if not args.queries:
        fail("say what to look for", mode)
    top = args.top or 10
    groups = [[q] for q in args.queries] if args.each else [args.queries]
    index, found_any = None, False
    for g in groups:
        ask = top * 5 if args.per_session else top + 1
        if args.exact:
            hits = claude_search.exact(g, ask, args.role, args.after, args.before, source, args.session, args.project)
        else:
            want = dict(queries=g, top=ask, role=args.role, after=args.after, before=args.before, session=args.session,
                        project=args.project, context=args.context or 0, source=source)
            hits = claude_search.remote(**want)
            if hits is None:  # no service: search here, without the reranker, which needs the GPU and seconds to load
                if index is None:
                    sys.stdout.flush()
                    if claude_search.GPU:
                        print(f"{NAME} search service unavailable; searching without the reranker", file=sys.stderr)
                    index = claude_search.ClaudeIndex()
                hits = index.search(**want)
        if args.per_session:
            hits = per_session(hits, top + 1)
        more = len(hits) > top
        hits = hits[:top]
        if args.each:
            print(f"== {g[0]}")
        if hits:
            found_any = True
            print(claude_search.show(hits, args.brief))
            footer(len(hits), more, args)
        else:
            nothing(args, mode)
        if args.each:
            print()
    sys.exit(0 if found_any else 1)


if __name__ == "__main__":
    main()
