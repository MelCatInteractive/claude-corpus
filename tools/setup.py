"""Run with uv run --no-project --python 3.13 tools/setup.py."""
import argparse
import subprocess
import sys

from paths import CONFIG, PROFILE, PYTHON, ROOT, VENV, check_profile

TOOLS = ROOT / "tools"


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def install_skill():
    target = CONFIG / "skills" / "claude-chat-recall" / "SKILL.md"
    template = TOOLS / "claude-chat-recall.md.in"
    text = template.read_text("utf-8").replace("CORPUS_ROOT", str(ROOT)).replace("CORPUS_PYTHON", str(PYTHON))
    if target.parent.is_symlink() or target.parent.is_junction() or target.is_symlink():
        sys.exit(f"Existing skill link left untouched. Review {target.parent}.")
    if target.exists():
        if target.read_text("utf-8") != text:
            sys.exit(f"Existing skill left untouched. Review {target} before installing.")
        print(f"Already installed at {target}")
        return
    if target.parent.exists() and any(target.parent.iterdir()):
        sys.exit(f"Existing skill folder left untouched. Review {target.parent}.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as out:
        out.write(text)
    print(f"Installed {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--gpu", action="store_true", help="Windows NVIDIA with GPU reranking")
    options.add_argument("--install-skill", action="store_true", help="Install only the personal recall skill")
    args = parser.parse_args()
    check_profile()
    if args.install_skill:
        if not PYTHON.is_file() or not (VENV / "corpus-ready").exists():
            parser.error("Finish setup before installing the skill.")
        install_skill()
        return

    mode = "gpu" if args.gpu else "cpu"
    if args.gpu and sys.platform != "win32":
        parser.error("The GPU package lock targets Windows. Use CPU mode here.")
    if VENV.exists() and (not PROFILE.exists() or PROFILE.read_text().strip() != mode):
        parser.error("An existing environment uses a different or unknown profile. Move .venv aside first.")
    if not VENV.exists():
        run("uv", "venv", "--python", (TOOLS / ".python-version").read_text().strip(), VENV)
        PROFILE.write_text(mode)
    (VENV / "corpus-ready").unlink(missing_ok=True)
    install = ("uv", "pip", "install", "--python", PYTHON)
    if args.gpu:
        run(*install, "--default-index", "https://download.pytorch.org/whl/cu130", "torch==2.14.1+cu130")
        run(*install, "-r", TOOLS / "requirements-gpu.lock")
        run(PYTHON, "-c", "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'CUDA unavailable')")
    else:
        run(*install, "-r", TOOLS / "requirements-cpu.txt")
    run("uv", "pip", "check", "--python", PYTHON)
    run(PYTHON, TOOLS / "fetch_models.py")
    (VENV / "corpus-ready").touch()
    print(f"Setup complete ({mode}). Run tools/update_claude_corpus.py with {PYTHON}.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
