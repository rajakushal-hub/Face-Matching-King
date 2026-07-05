import logging
from contextlib import asynccontextmanager

import numpy as np
import cv2
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from face_matching_king import FaceMatcher

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

matcher: FaceMatcher | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global matcher
    logger.info("Loading face matching model…")
    matcher = FaceMatcher(threshold=0.70)
    logger.info("Model ready.")
    yield


app = FastAPI(
    title="Face Matching Website",
    description="Upload two face images and get a similarity score.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the frontend
app.mount("/static", StaticFiles(directory="website"), name="static")


@app.get("/")
def root():
    return FileResponse("website/index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": matcher is not None}


@app.post("/match")
async def match_faces(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...),
    threshold: float = Form(0.70),
):
    if matcher is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    # Read uploaded files into numpy arrays
    def load_image(upload: UploadFile) -> np.ndarray:
        data = upload.file.read()
        arr  = np.frombuffer(data, dtype=np.uint8)
        img  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(
                status_code=400,
                detail=f"Cannot decode '{upload.filename}'. Use JPEG, PNG, TIFF, or BMP.",
            )
        return img

    img1 = load_image(image1)
    img2 = load_image(image2)

    try:
        result = matcher.match(img1, img2, threshold=threshold)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return result.to_dict()
