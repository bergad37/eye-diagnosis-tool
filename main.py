from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import os
import uuid

app = FastAPI()

# Allow the Vite dev server (and any deployed frontend) to call this API from the browser.
# Override with a comma-separated ALLOWED_ORIGINS env var in production if you want to lock it down.
_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
allow_origins = ["*"] if _origins in {"", "*"} else [o.strip() for o in _origins.split(",")]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """
    Render expects the process to bind to $PORT quickly.
    Model loading can be slow and/or require files that aren't present at deploy time,
    so we keep startup non-blocking and non-fatal by default.
    """
    preload = os.getenv("PRELOAD_MODELS", "0").lower() in {"1", "true", "yes"}
    if not preload:
        return

    # Warm models in the background so the server binds fast and requests
    # don't hit Gunicorn timeouts on first inference.
    import asyncio

    async def _warm():
        try:
            from scripts.predict import load_models
            await asyncio.to_thread(load_models)
        except Exception as e:
            # Don't crash the web process; prediction endpoint will surface errors if any.
            print(f"⚠️ Model warmup failed: {e}", flush=True)

    asyncio.create_task(_warm())


@app.get("/")
def home():
    return {"status": "running"}


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.post("/predict")
@app.post("/api/analyze")
async def predict(
    file: Optional[UploadFile] = File(None),
    image: Optional[UploadFile] = File(None),
):
    import asyncio

    # The frontend uploads under the field name "image"; keep "file" working too.
    upload = file or image
    if upload is None:
        raise HTTPException(status_code=422, detail="No image uploaded (expected form field 'file' or 'image').")

    os.makedirs("temp", exist_ok=True)

    file_path = f"temp/{uuid.uuid4()}.jpg"

    with open(file_path, "wb") as f:
        f.write(await upload.read())

    # Import here so the web server can start/bind quickly even if
    # ML dependencies are heavy or fail to load at boot time.
    from scripts.predict import run_prediction
    # Run CPU-heavy work off the event loop to avoid the server appearing hung.
    result = await asyncio.to_thread(run_prediction, file_path)

    os.remove(file_path)

    return result