"""A fake LM Studio (OpenAI-compatible) server for tests: /models, /embeddings, streaming /chat/completions."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from droneops.search import HashEmbedder


class FakeServer:
    def __init__(self, reply="The limit is 400 feet [1].", think=False):
        self.reply = reply
        self.think = think
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, obj):
                body = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._json({"data": [{"id": "qwen-test-27b"}, {"id": "text-embedding-nomic-embed-text-v1.5"}]})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, req))
                if self.path.endswith("/embeddings"):
                    vecs = HashEmbedder(64).embed(req["input"], "document")
                    return self._json({"data": [{"index": i, "embedding": v.tolist()} for i, v in enumerate(vecs)]})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                text = ("<think>hmm</think>" if outer.think else "") + outer.reply
                pieces = [text[i:i + 7] for i in range(0, len(text), 7)]
                for p in pieces:
                    ev = {"choices": [{"delta": {"content": p}}]}
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                usage = {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": len(pieces)}}
                self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
