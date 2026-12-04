import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from PyQt6.QtWidgets import QApplication

app = QApplication([])

from config import config
import ai_processor
from settings_window import SettingsDialog

# Migration: old config with provider=groq -> AI provider groq
print("provider", config.provider, "ai_provider", config.ai_provider)

d = SettingsDialog()
print("transcription:", [d._provider.itemText(i) for i in range(d._provider.count())])
print("ai:", [d._ai_provider.itemText(i) for i in range(d._ai_provider.count())])
print("llm rows visible (groq):", d._form.isRowVisible(d._local_llm_url))
d._ai_provider.setCurrentIndex(d._ai_provider.findData("local_llm"))
print("llm rows visible (local):", d._form.isRowVisible(d._local_llm_url))


class Fake(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        reply = {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": f"cleaned by {body['model']}",
                    },
                }
            ],
        }
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


srv = HTTPServer(("127.0.0.1", 0), Fake)
threading.Thread(target=srv.serve_forever, daemon=True).start()

config.set("provider", "local")
config.set("ai_provider", "local_llm")
config.set("local_llm_url", f"http://127.0.0.1:{srv.server_port}/v1")
config.set("local_llm_model", "test-model")
print(
    "missing_api_key:", config.missing_api_key, "missing_ai_key:", config.missing_ai_key
)
print("cleanup:", ai_processor.cleanup("um hello there"))
print("command:", ai_processor.apply_command("text", "make it formal"))

config.set("ai_provider", "groq")
print("groq missing key:", config.missing_ai_key, config.missing_api_key)
try:
    ai_processor.cleanup("hi")
except ai_processor.AIError as e:
    print("AIError:", e)
