"""Launch the live YOLOv8 surveillance pipeline + FastAPI dashboard."""

from __future__ import annotations

import argparse
import socket
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

from intruder_cv.app.server import create_app
from intruder_cv.config import load_pipeline_config


def _pick_available_port(host: str, preferred_port: int, max_tries: int = 20) -> int:
    for candidate in range(preferred_port, preferred_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, candidate))
                return candidate
            except OSError:
                continue
    return preferred_port


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Run live thermal/low-light intruder detection.")
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    parser.add_argument("--source", type=str, default=None, help="Override cam_01 source (0, video.mp4, or rtsp://...).")
    parser.add_argument("--weights", type=str, default=None, help="Override YOLO weights path.")
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    cfg = load_pipeline_config(args.config)
    if args.source is not None and cfg.streams:
        cfg.streams[0].source = args.source
    if args.weights is not None:
        cfg.detector.weights = args.weights

    host = args.host or cfg.server.host
    preferred_port = args.port or cfg.server.port
    port = args.port if args.port is not None else _pick_available_port(host, preferred_port)
    if port != preferred_port:
        print(f"Port {preferred_port} is busy; starting dashboard on http://{host}:{port}")

    app = create_app(cfg)
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
