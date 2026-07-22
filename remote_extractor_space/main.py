import io
import os

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image

app = FastAPI()

# --- Config ---
RETFOUND_HF_REPO_ID = os.getenv("RETFOUND_HF_REPO_ID", "gadbertrand/retfound-eye-diagnosis").strip()
RETFOUND_HF_FILENAME = os.getenv("RETFOUND_HF_FILENAME", "retfound_cfp_vit_large_clean.pth").strip()
GLAUCOMA_HF_REPO_ID = os.getenv("GLAUCOMA_HF_REPO_ID", "gadbertrand/retfound-eye-diagnosis").strip()
GLAUCOMA_HF_FILENAME = os.getenv("GLAUCOMA_HF_FILENAME", "glaucoma_resnet18.pth").strip()

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
if HF_TOKEN:
    os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", HF_TOKEN)

# Lazy-loaded models
_extractor = None
_glaucoma_model = None
_glaucoma_threshold = 0.788


def _get_extractor():
    global _extractor
    if _extractor is not None:
        return _extractor
    from src.models.retfound import RETFoundLoader
    from src.utils.feature_extractor import RETFoundExtractor
    loader = RETFoundLoader(repo_id=RETFOUND_HF_REPO_ID, filename=RETFOUND_HF_FILENAME, device="cpu")
    _extractor = RETFoundExtractor(loader.load())
    return _extractor


def _get_glaucoma_model():
    global _glaucoma_model, _glaucoma_threshold
    if _glaucoma_model is not None:
        return _glaucoma_model, _glaucoma_threshold

    import torch
    import torch.nn as nn
    import torchvision.models as tv_models
    from huggingface_hub import hf_hub_download

    weights_path = hf_hub_download(
        repo_id=GLAUCOMA_HF_REPO_ID,
        filename=GLAUCOMA_HF_FILENAME,
        token=HF_TOKEN or None,
    )
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)

    model = tv_models.resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, 2))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _glaucoma_model = model
    _glaucoma_threshold = float(checkpoint.get("threshold", 0.788))
    return _glaucoma_model, _glaucoma_threshold


# --- Endpoints ---

@app.get("/")
def root():
    return {"status": "ok", "message": "RETFound + Glaucoma API running"}


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    """Extract RETFound features for DR classification."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail=f"Expected image/*, got {file.content_type}")
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")
    try:
        feats = _get_extractor().extract(img)
        return {"features": np.asarray(feats, dtype=np.float32).flatten().tolist()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict_glaucoma")
async def predict_glaucoma(file: UploadFile = File(...)):
    """Run fine-tuned ResNet18 glaucoma classifier. Returns probability + binary prediction."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail=f"Expected image/*, got {file.content_type}")
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")
    try:
        import torch
        import torchvision.transforms as T

        transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        model, threshold = _get_glaucoma_model()
        with torch.no_grad():
            probs = torch.softmax(model(transform(img).unsqueeze(0)), dim=1).squeeze().numpy()

        glaucoma_prob = float(probs[1])
        detected = glaucoma_prob >= threshold
        return {
            "detected": detected,
            "probability_glaucoma": round(glaucoma_prob, 4),
            "probability_normal": round(float(probs[0]), 4),
            "threshold_used": round(threshold, 3),
            "label": "Glaucoma Suspect" if detected else "No Glaucoma",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

