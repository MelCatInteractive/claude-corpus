"""Download the selected profile's pinned model files and verify the primary weights."""

import hashlib
import sys

from paths import CROSS_ENCODER, EMBEDDER, GPU, RERANKER, model_path

MODELS = {  # name: (repo, revision, files to fetch, main file, its sha256)
    EMBEDDER: (
        "Qdrant/bge-small-en-v1.5-onnx-Q", "aa8f8b060edb00e03bfdd08813a2949946c8ba55",
        ["*.json", "*.onnx", "*.txt"], "model_optimized.onnx",
        "51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431"),
    CROSS_ENCODER: (
        "mixedbread-ai/mxbai-rerank-large-v2", "ca7e1ee484c37c0ddd8d178a9a5c33cec575c5e6",
        ["*.json", "*.safetensors", "*.txt", "*.jinja", "1_LogitScore/*"], "model.safetensors",
        "430e47b1754d2306fce32e560d3386a6a79850a91e5adf78d51fba9647022730"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name):
    repo, revision, patterns, main, want = MODELS[name]
    folder = model_path(name)
    from huggingface_hub import snapshot_download

    # The primary weights can finish before the tokenizer or config on an interrupted install.
    snapshot_download(repo, revision=revision, local_dir=str(folder), allow_patterns=patterns)
    got = sha256(folder / main)
    return got == want, f"{name}: {repo}@{revision[:8]} " + ("OK" if got == want else f"WRONG hash {got}")


def main():
    names = [EMBEDDER]
    if GPU:
        names.append(RERANKER)
    for name in names:
        good, line = fetch(name)
        print(line)
        if not good:
            sys.exit("Model verification failed. Move the affected model folder aside and retry setup.")

    import claude_search  # switches to offline mode after downloads
    _, device = claude_search.gpu_model()
    if GPU:
        if device != "GPU":
            sys.exit("ONNX Runtime did not start on CUDA.")
        claude_search.ClaudeIndex().load_reranker(RERANKER)
    print(f"Models loaded ({device}).")


if __name__ == "__main__":
    main()
