# Set up Claude Corpus

Work from the folder the user wants to keep. The recall skill stores absolute paths. A temporary checkout or a synced folder is a poor home for a private archive.

## 1. Confirm the scope

Before downloads, writes or log inspection, use [AskUserQuestion](https://code.claude.com/docs/en/tools-reference#askuserquestion-tool-behavior) with **Yes, proceed** and **No, cancel**. If unavailable, ask in chat. Respect any explicit choices already made.

> Would you like to set up Claude Corpus? I'll download the search software and models, archive your Claude Code conversations across all projects locally, and install the personal recall skill. The archive includes raw logs and tool output that may contain secrets. Results Claude reads enter the conversation.

Only proceed with explicit consent. Stop on cancellation or dismissal. Normal tool permissions still apply.

## 2. Check what fits

I use the [GPU setup](README.md#what-gets-downloaded) on a Windows PC with a 24 GB RTX 4090. It speeds up indexing my archive and lets a second model rerank search results. CPU mode uses the same embedding model and supports both keyword and semantic search with a much smaller download.

Check the user's OS, architecture, free space, [uv](https://docs.astral.sh/uv/getting-started/installation/) and any existing .venv/corpus-profile. On Windows x64 with NVIDIA hardware, check available GPU memory with nvidia-smi. Only Windows has been tested.

Look for session logs matching `projects/*/*.jsonl` under CLAUDE_CONFIG_DIR or the default ~/.claude. Estimate the archive size without reading chats. If corpus/source.txt exists, use its original profile. Keep CLAUDE_CONFIG_DIR consistent across setup, updates and recall.

Keep an existing setup unless the user wants a change. For a new install, weigh the size of the archive, available hardware and download cost. Use CPU when GPU support is uncertain. If both options make sense, recommend one in a sentence tied to this machine and ask whether the user wants the extra download.

Group unresolved choices into one prompt. Clarify ambiguous profiles, missing logs or storage concerns before importing. If there are no saved conversations yet, finish installation and recall setup, skip import and search, and explain how to run the first update.

## 3. Install

If uv is missing, use the official installation instructions linked above and get permission for any system changes. Run

```sh
uv run --no-project --python 3.13 tools/setup.py
```

Append --gpu for the Windows NVIDIA option. Wait for dependency checks, weight verification and model loading to pass. If a model download was interrupted, rerun the same command. If CUDA fails, offer CPU mode. Get permission before moving an existing .venv aside. Keep corpus/ intact.

The examples use Windows PowerShell. On other systems, adapt the commands to the local environment and verify each step.

## 4. Import and verify

```powershell
.\.venv\Scripts\python.exe tools/update_claude_corpus.py
```

Run one update at a time. Check the exit code and integrity summary. For a nonempty archive, verify search locally with the command below. Suppress stdout so private results stay outside the conversation. Check stderr for a GPU fallback. Exit 0 means a hit, 1 means no hits, and 2 indicates a usage or archive error.

```powershell
.\.venv\Scripts\python.exe tools/search.py "setting up Claude Corpus" --brief --top 1 > $null
```

A returned hit verifies that search runs. Only claim a relevant match after checking the passage with the user's permission.

## 5. Install recall

```powershell
.\.venv\Scripts\python.exe tools/setup.py --install-skill
```

Verify the printed destination and rendered paths. The [personal skill](https://code.claude.com/docs/en/skills#choose-where-skills-load) lives under skills/claude-chat-recall/SKILL.md in the selected Claude configuration directory. If the file differs, explain the conflict. Never overwrite it. Use /skills in Claude Code to confirm discovery when available. Distinguish file installation from confirmed discovery.

## Finish

Report the search mode, import counts or skipped import, checks, skill status and any unresolved issue. Give one usable next action. For example, after recall is available, suggest asking "What did we decide about database migrations?" Mention Update.bat on Windows or the update command above. For a custom profile, run updates with the same CLAUDE_CONFIG_DIR.
