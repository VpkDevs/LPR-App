"""FastAPI application for license plate recognition."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from lpr_app.pipeline import Recognizer

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/bmp", "image/webp"}

app = FastAPI(title="LPR App", version="0.1.0")
recognizer = Recognizer()


class RecognitionResponse(BaseModel):
    """API response model for plate recognition."""

    plate: str
    raw_text: str


@app.get("/health")
def health() -> dict[str, str]:
    """Return service health for load balancers and deployment checks."""
    return {"status": "ok"}


@app.post("/recognize", response_model=RecognitionResponse)
async def recognize_plate(file: Annotated[UploadFile, File(...)]) -> RecognitionResponse:
    """Recognize a license plate from an uploaded image."""
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Upload must be JPEG, PNG, BMP or WebP.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB upload limit.")
    suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as temp_file:
            temp_file.write(data)
            temp_file.flush()
            result = recognizer.recognize(temp_file.name)
    except RuntimeError as exc:
        # Server-side misconfiguration (e.g. OCR extras not installed), not a client error.
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return RecognitionResponse(plate=result.plate, raw_text=result.raw_text)
