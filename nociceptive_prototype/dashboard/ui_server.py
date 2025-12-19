from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

from dkt import PatientRegistry
from nociceptive_prototype.amm.memory import EpisodicMemory


class DashboardServer:
    """Serves the HTML dashboard plus JSON APIs for events and priors."""

    def __init__(self, host: str, port: int, data_dir: Path, patient_id: str | None = None) -> None:
        self.memory = EpisodicMemory(data_dir)
        self.patient_id = patient_id
        self.registry = PatientRegistry()
        template_path = Path(__file__).with_name("index.html")
        self.template = template_path.read_text(encoding="utf-8")
        handler = self._build_handler()
        self._server = ThreadingHTTPServer((host, port), handler)

    def _build_handler(self) -> Callable:
        memory = self.memory
        template = self.template
        patient_id = self.patient_id
        registry = self.registry

        class RequestHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                params = parse_qs(parsed.query)
                active_patient = params.get("patient_id", [patient_id])[0] or None

                if parsed.path == "/api/patients":
                    payload = [
                        {"patient_id": patient.patient_id, "alias": patient.alias}
                        for patient in registry.list_patients()
                    ]
                    payload.insert(0, {"patient_id": "", "alias": "Global"})
                    self._send_json(payload)
                    return

                if parsed.path == "/api/events":
                    payload = memory.recent_events(patient_id=active_patient, limit=30)
                    self._send_json(payload)
                    return

                if parsed.path == "/api/priors":
                    priors = [asdict(prior) for prior in memory.load_priors(patient_id=active_patient)]
                    self._send_json(priors)
                    return

                # Serve HTML for root path and all other paths
                if parsed.path == "/" or parsed.path == "":
                    self._send_html(template)
                else:
                    self._send_html(template)

            def log_message(self, format: str, *args) -> None:  # noqa: A003 - match BaseHTTPRequestHandler signature
                return  # silence default logging

            def _send_json(self, payload) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_html(self, content: str) -> None:
                body = content.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Expires", "0")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return RequestHandler

    def serve(self) -> None:
        print("Dashboard available at http://{0}:{1}".format(*self._server.server_address))
        try:
            self._server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down dashboard...")
        finally:
            self._server.server_close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the nociceptive prototype dashboard UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Host/IP to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Port to bind (default: 8080)")
    parser.add_argument(
        "--data-dir",
        default="nociceptive_prototype/data",
        help="Directory containing cnt_events.jsonl and prior_summary.json.",
    )
    parser.add_argument(
        "--patient-id",
        help="Patient to display (default: global aggregate).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    server = DashboardServer(
        host=args.host,
        port=args.port,
        data_dir=Path(args.data_dir),
        patient_id=args.patient_id,
    )
    server.serve()


if __name__ == "__main__":
    main()
