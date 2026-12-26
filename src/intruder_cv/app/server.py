"""FastAPI server exposing live MJPEG stream, latency telemetry, ROI updates, and alerts."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from intruder_cv.alerts.gemini_verifier import GeminiAlertVerifier
from intruder_cv.config import PipelineConfig
from intruder_cv.pipeline.intrusion import IntrusionZone
from intruder_cv.pipeline.runner import SurveillancePipeline

STATIC_DIR = Path(__file__).parent / "static"


class ROIPolygonPayload(BaseModel):
    name: str = "restricted_zone_1"
    polygon: list[tuple[float, float]]


def create_app(config: PipelineConfig) -> FastAPI:
    verifier = GeminiAlertVerifier(config.gemini_verifier)
    pipeline = SurveillancePipeline(config=config, verifier=verifier)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        pipeline.start()
        try:
            yield
        finally:
            pipeline.stop()

    app = FastAPI(title="Thermal & Low-Light Intruder Detection", lifespan=lifespan)

    snapshot_dir = Path(config.gemini_verifier.output_dir) / "snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/snapshots", StaticFiles(directory=str(snapshot_dir)), name="snapshots")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok",
            "streams": [{"id": s.id, "name": s.name, "modality": s.modality} for s in config.streams],
            "gemini_enabled": verifier._client is not None,
        }

    @app.get("/api/metrics")
    def metrics() -> dict:
        return {
            "profiler": pipeline.profiler.summary(),
            "alerts_count": len(verifier.recent_incidents()),
        }

    @app.get("/api/alerts")
    def alerts() -> dict:
        return {"incidents": verifier.recent_incidents()}

    @app.post("/api/streams/{stream_id}/roi")
    def update_roi(stream_id: str, payload: ROIPolygonPayload) -> dict:
        if stream_id not in pipeline._readers:
            raise HTTPException(status_code=404, detail=f"Unknown stream: {stream_id}")
        if len(payload.polygon) < 3:
            raise HTTPException(status_code=400, detail="ROI polygon requires at least 3 points")
        zone = IntrusionZone(
            name=payload.name,
            polygon=tuple((float(x), float(y)) for x, y in payload.polygon),
        )
        pipeline.evaluator.update_zones(stream_id, [zone])
        return {"updated": True, "stream_id": stream_id, "zone": payload.name}

    @app.get("/video/{stream_id}")
    def video_feed(stream_id: str) -> StreamingResponse:
        if stream_id not in pipeline._readers:
            raise HTTPException(status_code=404, detail=f"Unknown stream: {stream_id}")

        def frame_generator():
            while True:
                jpg = pipeline.get_latest_jpeg(stream_id)
                if jpg is None:
                    time.sleep(0.02)
                    continue
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                )
                time.sleep(0.025)

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    return app
