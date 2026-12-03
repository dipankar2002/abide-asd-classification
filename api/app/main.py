from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="ABIDE ASD/TD Research API",
    description="Local API for an educational fMRI research prototype.",
    version="0.1.0",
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
        "model_loaded": False,
        "note": "Inference endpoint has not been added yet.",
    }