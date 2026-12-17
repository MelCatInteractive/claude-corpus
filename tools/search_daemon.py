"""The warm search service: keeps the vectors, the query model and the reranker loaded, so a search takes a fraction
of a second instead of seconds of loading. claude_search.remote() starts it on first use; it exits after IDLE seconds
with no search. It's never started at login or kept alive by anything else.

    pythonw tools/search_daemon.py      (claude_search.remote() does this, detached)

Listens on 127.0.0.1:PORT only. Every request must carry the token in corpus/search_daemon.token and the Host
127.0.0.1:PORT. POST /search takes
ClaudeIndex.search's arguments as JSON and returns its hits; GET /health returns the signature of the code and the
settings it runs, so a client can tell it's stale and restart it; POST /quit stops it (the update calls this before
embedding, to free the GPU). Logs to corpus/search_daemon.log.
"""

import hashlib
import json
import logging
import os
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import claude_search  # noqa: E402

PORT = 8772
IDLE = 300
CORPUS = claude_search.ROOT / "corpus"
TOKEN, LOCK, LOG = CORPUS / "search_daemon.token", CORPUS / "search_daemon.lock", CORPUS / "search_daemon.log"


def signature():
    """What the service runs: its code and the live settings. A client restarts a service whose signature differs."""
    h = hashlib.sha256()
    for name in ("claude_search.py", "claude_fts.py", "search_daemon.py", "block_text.py", "paths.py"):
        h.update((HERE / name).read_bytes())
    h.update(str(claude_search.RERANKER).encode())
    return h.hexdigest()[:16]


def token():
    if not TOKEN.exists():
        TOKEN.write_text(secrets.token_hex(24), encoding="utf-8")
    return TOKEN.read_text(encoding="utf-8").strip()


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # True lets a second process bind the same port on Windows: two services
    daemon_threads = True


class Handler(BaseHTTPRequestHandler):
    def allowed(self):
        return (self.headers.get("Host") == f"127.0.0.1:{PORT}"
                and secrets.compare_digest(self.headers.get("X-Token", ""), self.server.token))

    def reply(self, code, body):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.allowed():
            return self.reply(403, {"error": "forbidden"})
        if self.path == "/health":
            return self.reply(200, {"signature": self.server.signature, "ready": self.server.ready.is_set(),
                                    "pid": os.getpid()})
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        if not self.allowed():
            return self.reply(403, {"error": "forbidden"})
        if self.path == "/quit":
            self.reply(200, {"ok": True})
            self.server.stop.set()
            return
        if self.path != "/search":
            return self.reply(404, {"error": "not found"})
        try:
            ask = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            self.server.ready.wait()
            with self.server.busy:
                self.server.last = time.time()
                hits = self.server.index.search(**ask, **self.server.extra)
                self.server.last = time.time()
            self.reply(200, {"hits": hits})
        except Exception as e:  # a bad request must not take the service down
            logging.exception("search failed")
            self.reply(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, *args):
        pass


def main():
    logging.basicConfig(filename=LOG, level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        if time.time() - LOCK.stat().st_mtime < 60:
            return  # another copy is starting
        LOCK.unlink(missing_ok=True)  # left by a service that was killed
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        server = Server(("127.0.0.1", PORT), Handler)  # bound before anything loads, so a second copy fails here
    except OSError:
        LOCK.unlink(missing_ok=True)
        return
    server.token, server.signature = token(), signature()
    server.ready, server.stop, server.busy, server.last = threading.Event(), threading.Event(), threading.Lock(), time.time()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    started = time.time()
    server.index = claude_search.ClaudeIndex()
    server.extra = {"rerank": claude_search.RERANKER}
    if claude_search.RERANKER:
        loading = threading.Thread(target=server.index.load_reranker, args=(claude_search.RERANKER,), daemon=True)
        loading.start()
    server.index.refresh()
    server.index.search(["warm up"], top=1, **server.extra)
    server.ready.set()
    logging.info(f"ready in {time.time() - started:.1f}s: {server.signature}")
    try:
        while not server.stop.wait(5) and time.time() - server.last < IDLE:
            pass
        server.shutdown()
    finally:
        server.server_close()
        LOCK.unlink(missing_ok=True)
        logging.info("stopped")


if __name__ == "__main__":
    main()
