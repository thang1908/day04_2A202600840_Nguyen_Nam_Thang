from __future__ import annotations

import json
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT_DIR = Path(__file__).resolve().parent
UI_DIR = ROOT_DIR / "demo_ui"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent.graph import run_agent


def load_cases() -> list[dict[str, Any]]:
    return json.loads((ROOT_DIR / "data" / "graded_cases.json").read_text(encoding="utf-8"))


def to_json_response(handler: BaseHTTPRequestHandler, payload: Any, status: int = 200) -> None:
    body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def case_summary(case: dict[str, Any]) -> dict[str, Any]:
    expected = case.get("expected", {})
    return {
        "id": case["id"],
        "category": case.get("category", ""),
        "query": case["query"],
        "expect_saved_order": expected.get("expect_saved_order", False),
        "required_tools": expected.get("required_tools", []),
    }


def load_result() -> dict[str, Any]:
    path = ROOT_DIR / "result.json"
    if not path.exists():
        return {"status": "missing", "cases": []}
    return json.loads(path.read_text(encoding="utf-8"))


class DemoHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/cases":
            to_json_response(self, [case_summary(case) for case in load_cases()])
            return
        if parsed.path == "/api/result":
            to_json_response(self, load_result())
            return

        relative = "index.html" if parsed.path in {"/", ""} else parsed.path.lstrip("/")
        path = (UI_DIR / relative).resolve()
        if not str(path).startswith(str(UI_DIR.resolve())) or not path.exists() or path.is_dir():
            self.send_error(404)
            return

        content = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/run":
            self.send_error(404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            query = str(payload.get("query", "")).strip()
            provider = str(payload.get("provider", "openai")).strip() or "openai"
            model_name = str(payload.get("model_name", "")).strip() or None
            today = str(payload.get("today", "2026-06-01")).strip() or "2026-06-01"
            if not query:
                to_json_response(self, {"error": "Missing query."}, status=400)
                return

            result = run_agent(query, provider=provider, model_name=model_name, today=today)
            to_json_response(self, result.model_dump())
        except Exception as exc:
            to_json_response(
                self,
                {
                    "error": exc.__class__.__name__,
                    "message": str(exc),
                },
                status=500,
            )

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[demo] {self.address_string()} - {format % args}")


def main() -> int:
    port = 8787
    server = ThreadingHTTPServer(("127.0.0.1", port), DemoHandler)
    print(f"Demo UI running at http://127.0.0.1:{port}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
