"""Display and index the same tool description everywhere."""
import json

MAIN_INPUT = ("command", "file_path", "path", "pattern", "query", "url", "prompt", "skill", "subject", "notebook_path")
LAUNCH = ("Agent", "Task")


def readable(role, tool, text, args, whole=False):
    """The text to embed and show: a tool call as "Bash: <description> | <command>", anything else as written.
    whole: a tool call with every field of its input, one per line, for the reader; never embedded."""
    if role != "tool":
        return text
    try:
        args = json.loads(args or "{}")
    except ValueError:
        args = {}
    args = args if isinstance(args, dict) else {}
    if whole and args:
        return f"{tool}:\n" + "\n".join(f"{k}: {v if isinstance(v, str) else json.dumps(v)}" for k, v in args.items())
    if tool in LAUNCH:  # the brief itself is embedded once, as the sub-agent's prompt
        return " ".join(f"{tool}: {args.get('description') or ''} ({args.get('subagent_type') or 'agent'})".split())
    main = next((" ".join(str(args[k]).split())[:300] for k in MAIN_INPUT if args.get(k)), "")
    return " ".join(f"{tool}: {' | '.join(x for x in (str(args.get('description') or ''), main) if x)}".split())
