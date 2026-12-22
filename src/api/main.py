"""FastAPI inference service.

Run:  uvicorn src.api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import base64
import io
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError

from src.api.service import InspectionService, UnknownBackboneError
from src.utils.logging import get_logger, setup_logging

MAX_UPLOAD_BYTES = 20 * 2**20
MAX_PIXELS = 50_000_000
log = get_logger("api")


def _png_base64(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def decode_image(payload: bytes) -> Image.Image:
    """Validate and decode an uploaded image, raising HTTP 4xx on bad input."""
    if not payload:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File larger than {MAX_UPLOAD_BYTES // 2**20} MB.")
    try:
        with Image.open(io.BytesIO(payload)) as probe:
            probe.verify()
        image = Image.open(io.BytesIO(payload))
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(status_code=413, detail="Image has too many pixels.")
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="File is not a valid image.") from exc
    return image


def create_app(service: InspectionService | None = None) -> FastAPI:
    """Build the app. Pass a ``service`` in tests; otherwise models load at start-up."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging()
        app.state.service = service or InspectionService.from_config()
        log.info("Service ready", extra={"fields": {"backbones": app.state.service.backbones}})
        yield

    app = FastAPI(title="InspectAI", version="1.0.0", lifespan=lifespan,
                  description="Industrial visual anomaly detection (ResNet-18 vs DINOv2).")

    def get_service(request: Request) -> InspectionService:
        svc: InspectionService = request.app.state.service
        if not svc.backbones:
            raise HTTPException(status_code=503, detail="No models loaded; build memory banks first.")
        return svc

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        svc: InspectionService = request.app.state.service
        return {"status": "ok" if svc.backbones else "degraded",
                "models_loaded": svc.backbones, **svc.device_description}

    @app.get("/models")
    def models(request: Request) -> dict[str, Any]:
        return {"models": get_service(request).describe()}

    @app.post("/predict")
    async def predict(
        request: Request,
        file: UploadFile = File(..., description="Image to inspect"),
        backbone: str = Form("dinov2_small"),
        include_overlay: bool = Form(True),
        include_mask: bool = Form(False),
    ) -> dict[str, Any]:
        svc = get_service(request)
        if backbone not in svc.backbones:
            raise HTTPException(status_code=400, detail=f"Unknown backbone '{backbone}'. Available: {svc.backbones}")
        image = decode_image(await file.read())
        try:
            result = svc.predict(image, backbone)
        except UnknownBackboneError as exc:
            raise HTTPException(status_code=400, detail=f"Unknown backbone {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - never leak a stack trace to clients
            log.exception("Inference failed")
            raise HTTPException(status_code=500, detail="Inference failed.") from exc
        body = result.summary()
        body["heatmap_png_base64"] = _png_base64(result.heatmap_rgb)
        if include_overlay:
            body["overlay_png_base64"] = _png_base64(result.overlay_rgb)
        if include_mask and result.mask is not None:
            body["mask_png_base64"] = _png_base64(result.mask * 255)
        log.info("Prediction", extra={"fields": {k: body[k] for k in ("backbone", "score", "decision", "inference_ms")}})
        return body

    return app


app = create_app()
