"""Bring the Claude-session corpus up to date in one go. Safe to run any time, as often as you like.

    python tools/update_claude_corpus.py

0. tools/archive_raw.py keeps a gzipped copy of every new or changed file under ~/.claude/projects and
   ~/.claude/history.jsonl in corpus/raw/, before anything else, so nothing Claude Code deletes is lost.
1. tools/build_claude_corpus.py adds every new block from ~/.claude/projects to corpus/claude.sqlite
   (existing rows keep their id and text) and fills in the detail columns where they're missing.
2. tools/claude_search.py embeds the new rows (only those), of every role.
3. tools/claude_fts.py adds them to the word index, for hybrid search.
4. tools/test_claude_search.py checks the search and the coverage.

Shows each stage's progress, then a summary: the time it covers, what the new rows hold (messages, words,
tokens), anything the self-test or the import found wrong, and the corpus totals.
In a terminal both are drawn with rich (live bars, a bordered panel); captured, as by Claude's Bash, progress is a
plain line per fifth on stderr and the summary is Markdown that Claude can relay as it is. A second run straight
after adds nothing. Writes go in short batches, so agents reading the database barely wait.
"""

import os
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import archive_raw  # noqa: E402
import build_claude_corpus  # noqa: E402
import claude_fts  # noqa: E402
import claude_search  # noqa: E402
import test_claude_search  # noqa: E402

from rich.console import Console, Group  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.progress import (BarColumn, Progress as Bars, SpinnerColumn, TaskProgressColumn, TextColumn,  # noqa: E402
                           TimeRemainingColumn)

LOCK = build_claude_corpus.OUT.with_name("claude_update.lock")
NAME = "[claude-chat-recall]"
BAR = 20


def clock(seconds):
    seconds = round(seconds)
    return f"{seconds // 60}m {seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"


class Progress:
    """Stage progress on stderr: rich's live bars in a terminal; captured, a line at each fifth, since redrawn
    frames would pile up there."""

    def __init__(self):
        self.bars, self.task = None, None
        if sys.stderr.isatty():
            self.bars = Bars(SpinnerColumn(finished_text="[green]✓"), TextColumn("{task.description:<10}"),
                             BarColumn(bar_width=28), TaskProgressColumn(),
                             TimeRemainingColumn(compact=True, elapsed_when_finished=True), console=Console(stderr=True))
            self.bars.start()

    def stage(self, name):
        if self.bars:
            self.finish()
            self.task = self.bars.add_task(name, total=None)
        else:
            self.name, self.began, self.fifth = name, time.time(), 0
            self.line(f"{name} ...")

    def step(self, done, total):
        if not total:
            return
        if self.bars:
            self.bars.update(self.task, completed=done, total=total)
            return
        if 5 * done // total <= self.fifth:
            return
        self.fifth, spent = 5 * done // total, time.time() - self.began
        fill = BAR * done // total
        left = f" · ~{clock(spent * (total - done) / done)} left" if done < total else ""
        self.line(f"{self.name:<10} {'━' * fill}{'─' * (BAR - fill)} {100 * done // total:>3}%  {clock(spent)}{left}")

    def line(self, text):
        sys.stderr.write(f"  {text}\n")
        sys.stderr.flush()

    def finish(self):
        if self.task is not None:
            total = self.bars.tasks[self.task].total or 1
            self.bars.update(self.task, completed=total, total=total)
            self.task = None

    def end(self):
        if self.bars:
            self.finish()
            self.bars.stop()
            self.bars = None


def when(ts):
    d = datetime.fromisoformat(ts)
    return f"{d.day} {d:%b %H:%M}"


def short(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1e4 else f"{n:,}"


def facts(c, last, problems):
    """What the summary says, for either look: what the new rows hold, and anything wrong."""
    db = claude_search.connect()
    new = "FROM blocks b WHERE b.id > ?"
    roles, words = Counter(), Counter()
    for role, text in db.execute(f"SELECT b.role, b.text {new}", (last,)):
        roles[role] += 1
        words[role] += len(text.split()) if role in ("user", "reply", "thinking") else 0
    previous = db.execute("SELECT max(ts_local) FROM blocks WHERE id <= ?", (last,)).fetchone()[0]
    tokens = db.execute("SELECT coalesce(sum(input_tokens + cache_creation_tokens + cache_read_tokens + output_tokens), 0), "
                        "coalesce(sum(output_tokens), 0) FROM messages WHERE message_id IN "
                        "(SELECT message_id FROM blocks WHERE id > ?)", (last,)).fetchone()
    since = db.execute("SELECT min(ts_local) FROM blocks").fetchone()[0]
    db.close()
    return dict(
        problems=problems, added=c["added"],
        covers=f"{when(previous)} → now" if previous else "everything",
        messages=(roles["user"], roles["reply"]), words=(words["user"], words["reply"], words["thinking"]),
        tokens=tuple(short(t) for t in tokens),
        total=f"Rows {c['rows']:,} · Sessions {c['sessions_main']:,} · "
              f"Agents {c['sessions_subagent'] + c['sessions_workflow']:,} · since {datetime.fromisoformat(since):%b %Y}",
    )


def sections(f):
    """The summary's parts, shared by both looks: a title, then (HEADING, lines) sections; ** marks bold."""
    if f["added"]:
        you, claude, thinking = f["words"]
        parts = [("MESSAGES", [f"You: **{f['messages'][0]:,}**", f"Claude: **{f['messages'][1]:,}**"]),
                 ("WORDS", [f"You: **{you:,}**", f"Claude: **{claude:,}**", f"Thinking: **{thinking:,}**"]),
                 ("TOKENS", [f"Total: **{f['tokens'][0]}**", f"Written by Claude: **{f['tokens'][1]}**"])]
    else:
        parts = [("NOTHING NEW", ["No new messages since the last update"])]
    if f["problems"]:
        parts.append(("PROBLEMS", [f"⚠ {p}" for p in f["problems"]]))
    return f"CLAUDE CORPUS UPDATED · {f['covers']}", parts


def markdown(f):
    """For Claude to relay as it is: a bold caps heading, its lines under it, a blank line, the totals last."""
    title, parts = sections(f)
    return "\n\n".join([f"**{title}**"] + ["  \n".join([f"**{h}**"] + lines) for h, lines in parts]
                        + [f"**Corpus** · {f['total']}"])


def panel(f):
    """For a terminal: the same sections in a panel, red if anything is wrong."""
    title, parts = sections(f)
    colour = "red" if f["problems"] else "green"
    bold = lambda line: re.sub(r"\*\*(.+?)\*\*", r"[bold cyan]\1[/]", line)  # noqa: E731
    body = [f"[bold {colour}]{title}"]
    for heading, lines in parts:
        body += ["", f"[bold {'red' if heading == 'PROBLEMS' else 'white'}]{heading}"] + [bold(line) for line in lines]
    body += ["", f"[bold]Corpus[/] [dim]· {f['total']}"]
    return Panel(Group(*body), border_style=colour, padding=(1, 2), width=min(Console().width, 90))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        sys.exit(f"Update lock exists at {LOCK}. Only remove it after confirming no update is running.")
    progress = Progress()
    try:
        progress.stage("archiving")
        archive_raw.archive(progress.step)
        db = build_claude_corpus.connect()
        last = db.execute("SELECT coalesce(max(id), 0) FROM blocks").fetchone()[0]
        db.close()
        progress.stage("reading")
        c = build_claude_corpus.update(progress)
        if not c["rows"]:
            progress.end()
            sys.exit(f"No messages found in {build_claude_corpus.LOGS}. Start a Claude Code session first.")
        claude_search.stop_service()  # frees the GPU; the next search starts it again on the new vectors
        progress.stage("embedding")
        claude_search.embed_new(progress=lambda done, total, _: progress.step(done, total))
        progress.stage("indexing")
        claude_fts.update()
        progress.stage("self-test")
        problems = test_claude_search.run(c)
        progress.end()
        f = facts(c, last, problems)
        if sys.stdout.isatty():
            Console().print(panel(f))
        else:
            print(markdown(f))
        if f["problems"]:
            sys.exit(1)
    finally:
        progress.end()
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
