from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from .inference import (
    InputValidationError,
    model_file_present,
    predict_from_text,
)

MAX_UPLOAD_BYTES = 20_000_000
ALLOWED_EXTENSIONS = {".1d", ".txt", ".csv"}

app = FastAPI(
    title="ABIDE ASD/TD Research API",
    description="Local API for an educational fMRI research prototype.",
    version="0.2.0",
)

allowed_origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/", tags=["service"])
def root() -> dict[str, str]:
    return {
        "service": "ABIDE ASD/TD Research API",
        "docs": "/docs",
    }


@app.get("/health", tags=["service"])
def health() -> dict[str, str | bool]:
    return {
        "status": "ok",
        "model_file_present": model_file_present(),
        "note": "Model loads when a prediction request is received.",
    }


@app.post("/predict", tags=["prediction"])
async def predict(
    file: UploadFile = File(...),
) -> dict[str, str | float | int]:
    filename = Path(file.filename or "uploaded-file").name
    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Use a .1D, .txt, or .csv processed CC200 ROI time-series file.",
        )

    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()

    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File is too large. The maximum upload size is 20 MB.",
        )

    try:
        text = contents.decode("utf-8")
    except UnicodeDecodeError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The file must be UTF-8 encoded text.",
        ) from error

    try:
        result = predict_from_text(text)
    except InputValidationError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error

    result["filename"] = filename
    return result