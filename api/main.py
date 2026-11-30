"""HTTP API for Food101 image classification using the bundled ONNX model."""

from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import AsyncIterator

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from api.class_names import CLASS_NAMES
from api.schemas import HealthResponse, Prediction, PredictionResponse

MODEL_PATH = Path(__file__).resolve().parents[1] / "food_classifier_model" / "food_classifier.onnx"
IMAGE_SIZE = 224
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"ONNX model not found: {MODEL_PATH}")

    session = ort.InferenceSession(
        str(MODEL_PATH), providers=["CPUExecutionProvider"]
    )
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]
    if input_meta.shape[1:] != [IMAGE_SIZE, IMAGE_SIZE, 3]:
        raise RuntimeError(f"Unexpected model input shape: {input_meta.shape}")
    if output_meta.shape[-1] != len(CLASS_NAMES):
        raise RuntimeError(f"Unexpected model output shape: {output_meta.shape}")

    app.state.model_session = session
    app.state.model_input_name = input_meta.name
    yield


app = FastAPI(
    title="FeastAI API",
    description="Classify food images with the FeastAI Food101 model.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["service"])
async def root() -> dict[str, str]:
    return {"service": "FeastAI API", "docs": "/docs", "health": "/health"}


def _predict(
    session: ort.InferenceSession,
    input_name: str,
    image_bytes: bytes,
    filename: str | None,
    top_k: int,
) -> PredictionResponse:
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413, detail="Image dimensions are too large."
                )
            image = source.convert("RGB").resize(
                (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
            )
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            status_code=400, detail="Uploaded file is not a valid supported image."
        ) from exc

    # The model expects float32 RGB pixels in NHWC order, without normalization.
    input_tensor = np.asarray(image, dtype=np.float32)[np.newaxis, ...]
    output = session.run(None, {input_name: input_tensor})[0]
    probabilities = np.asarray(output, dtype=np.float32).reshape(-1)
    if probabilities.size != len(CLASS_NAMES):
        raise HTTPException(status_code=500, detail="Model returned an invalid output.")

    top_indices = np.argsort(probabilities)[-top_k:][::-1]
    return PredictionResponse(
        filename=filename,
        predictions=[
            Prediction(label=CLASS_NAMES[index], confidence=float(probabilities[index]))
            for index in top_indices
        ],
    )


@app.get("/health", response_model=HealthResponse, tags=["service"])
async def health() -> HealthResponse:
    return HealthResponse(status="ok", model_ready=True)


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(
    image: UploadFile = File(..., description="Food image (JPEG, PNG, or WebP)."),
    top_k: int = Query(default=5, ge=1, le=len(CLASS_NAMES)),
) -> PredictionResponse:
    image_bytes = await image.read(MAX_UPLOAD_BYTES + 1)
    await image.close()
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    return await run_in_threadpool(
        _predict,
        image_bytes=image_bytes,
        filename=image.filename,
        input_name=app.state.model_input_name,
        session=app.state.model_session,
        top_k=top_k,
    )
