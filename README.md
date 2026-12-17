<img width="2400" height="800" alt="gold-slab--github-readme-banner-2400x800" src="https://github.com/user-attachments/assets/527ca5f0-e106-4fea-a531-999524f2dce0" />

# Claude Corpus

Claude Corpus is a local, searchable archive of your Claude Code conversations across projects. Search by meaning or exact words, then use a result's ID to read the surrounding exchange.

[Set up with Claude Code](#set-up-with-claude-code)

## Ask about a past conversation

Setup installs a personal Claude Code skill called `claude-chat-recall`. From any project, ask Claude to find a past conversation in your own words or call the skill directly.

```text
/claude-chat-recall What colour did I want new replies to light up?
```

## Update the archive

```text
/claude-chat-recall update
```

Search uses the last import. Run an update to include recent conversations while the original logs are still available. The first import can take a while. Later updates skip unchanged logs.

On Windows you can also double-click `Update.bat`. For a custom profile, keep `CLAUDE_CONFIG_DIR` set to the same location you used during setup.

## What gets downloaded

I tested Claude Corpus on Windows with an RTX 4090 (24 GB). CPU mode may work on macOS and Linux. Both are untested, so ask your agent to adapt the Windows instructions and verify the result.

| Mode | Search | Model download |
| --- | --- | --- |
| CPU (default) | Keyword and semantic search with [BGE Small](https://huggingface.co/Qdrant/bge-small-en-v1.5-onnx-Q) | About 67 MB |
| NVIDIA GPU on Windows x64 | GPU indexing and [Mixedbread Rerank Large v2](https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2) to reorder the top matches | About 3.2 GB for both models, plus [PyTorch](https://pytorch.org/get-started/locally/) and NVIDIA libraries |

Setup uses [uv](https://docs.astral.sh/uv/getting-started/installation/) to install Python and packages from [PyPI](https://pypi.org/). It downloads the selected models and checks the main weights against the [pinned checksums](tools/fetch_models.py).

## Privacy

Indexing and search run locally. Text returned to Claude Code enters its conversation context.

An update archives regular files under the selected profile's projects directory and its history.jsonl. It skips symbolic links and nested directory junctions. The compressed archive can contain secrets, code and tool output. The searchable database keeps tool calls and inputs and excludes tool results. Deleting a source log does not erase archived copies.

In GPU mode, a local search service listens on 127.0.0.1 during use and exits after five idle minutes.

Back up corpus/ privately. Keep corpus/, backups/, models/ and .venv/ out of commits and support requests. Never share a working installation as a ZIP.

## Set up with Claude Code

Clone this repository or extract its ZIP into a private, unsynced folder you plan to keep. Open that folder in Claude Code and paste this prompt.

> Read SETUP.md and set up Claude Corpus for me.

Claude asks before downloading models, archiving conversations and installing the skill. For manual installation, follow [SETUP.md](SETUP.md).

Look for `claude-chat-recall` in `/skills`. To remove the skill, delete the installed `SKILL.md` shown by setup and remove its folder if empty. Your archive stays in `corpus/`.

## Use PowerShell directly

Choose a command to run from the repository folder. Replace 42 with an ID from your results.

```powershell
.\.venv\Scripts\python.exe tools/search.py "why we changed the schema" --top 5
.\.venv\Scripts\python.exe tools/search.py --exact "CREATE TABLE" --role tool
.\.venv\Scripts\python.exe tools/search.py --read claude:42
.\.venv\Scripts\python.exe tools/update_claude_corpus.py
```

Run `tools/search.py --help` for date, project and session filters.
