import os
import numpy as np
from datetime import datetime
from pathlib import Path
import time
import faulthandler
from PIL import Image
import joblib
import requests
from dotenv import load_dotenv
from typing import Any, Optional, Union, cast

load_dotenv()

# -------------------
# Config
# -------------------
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models/aptos_classifier.pkl"
SCALER_PATH = BASE_DIR / "models/scaler.pkl"
GLAUCOMA_MODEL_PATH = BASE_DIR / "models/glaucoma_classifier.pkl"
GLAUCOMA_SCALER_PATH = BASE_DIR / "models/glaucoma_scaler.pkl"
GLAUCOMA_E2E_PATH = BASE_DIR / "models/glaucoma_resnet18.pth"
WEIGHTS_PATH = BASE_DIR / "models/checkpoints/retfound_cfp_vit_large_clean.pth"

CONFIDENCE_THRESHOLD = 0.60

# Remote inference (recommended for Render Free tier)
RETFOUND_REMOTE_URL = os.getenv("RETFOUND_REMOTE_URL", "").strip().rstrip("/")
RETFOUND_REMOTE_TOKEN = os.getenv("RETFOUND_REMOTE_TOKEN", "").strip()
RETFOUND_REMOTE_TIMEOUT_S = float(os.getenv("RETFOUND_REMOTE_TIMEOUT_S", "60"))

# Glaucoma remote endpoint — defaults to same Space as RETFound extractor
GLAUCOMA_REMOTE_URL = os.getenv("GLAUCOMA_REMOTE_URL", RETFOUND_REMOTE_URL).strip().rstrip("/")
RETFOUND_HF_REPO_ID = os.getenv("RETFOUND_HF_REPO_ID", "gadbertrand/retfound-eye-diagnosis").strip()
RETFOUND_HF_FILENAME = os.getenv("RETFOUND_HF_FILENAME", "retfound_cfp_vit_large_clean.pth").strip()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()

# Render free tier typically has 512MB RAM; local RETFound is likely to OOM.
IS_RENDER = bool(os.getenv("RENDER")) or bool(os.getenv("RENDER_SERVICE_ID"))
ALLOW_LOCAL_RETF0UND_ON_RENDER = os.getenv("ALLOW_LOCAL_RETFOUND_ON_RENDER", "0").lower() in {
    "1",
    "true",
    "yes",
}

# -------------------
# Clinical mappings
# -------------------
severity_map = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR"
}

clinical_description = {
    0: "No signs of diabetic retinopathy detected.",
    1: "Microaneurysms only. Early signs present.",
    2: "Moderate NPDR with exudates or cotton-wool spots.",
    3: "Severe NPDR with hemorrhages or IRMA.",
    4: "Proliferative DR with neovascularization. High risk of vision loss."
}

recommendations = {
    0: ["Annual eye exam.", "Maintain glucose & BP control."],
    1: ["Follow-up in 12 months.", "Optimize diabetes management."],
    2: ["Follow-up in 6 months.", "Refer to ophthalmologist."],
    3: ["Urgent referral (1–2 months).", "Consider PRP treatment."],
    4: ["IMMEDIATE referral.", "Anti-VEGF or surgery may be needed."]
}

risk_level = {
    0: "LOW",
    1: "LOW-MODERATE",
    2: "MODERATE",
    3: "HIGH",
    4: "CRITICAL"
}

followup_timeline = {
    0: "12 months",
    1: "12 months",
    2: "6 months",
    3: "1–2 months",
    4: "Immediate"
}

referral_required = {
    0: False,
    1: False,
    2: True,
    3: True,
    4: True
}

# -------------------
# Glaucoma clinical mappings
# -------------------
glaucoma_label_map = {
    0: "No Glaucoma",
    1: "Glaucoma Suspect"
}

glaucoma_clinical_description = {
    0: "No glaucomatous changes detected in the optic disc or nerve fiber layer.",
    1: "Structural changes consistent with glaucoma detected (increased cup-to-disc ratio or nerve fiber loss)."
}

glaucoma_recommendations = {
    0: ["Routine eye examination every 1-2 years.", "Monitor intraocular pressure at regular checkups."],
    1: ["Urgent referral to ophthalmologist for full glaucoma workup.", "Visual field testing and OCT of optic nerve recommended.", "Measure intraocular pressure immediately."]
}

glaucoma_risk_level = {
    0: "LOW",
    1: "HIGH"
}

glaucoma_followup_timeline = {
    0: "12-24 months",
    1: "Within 1 month"
}

glaucoma_referral_required = {
    0: False,
    1: True
}

# -------------------
# AI recommendations
# -------------------
def _generate_ai_recommendations(pred: int, confidence: float, referral_urgency: str) -> list:
    """Call Claude to generate contextual recommendations. Falls back to hardcoded on any failure."""
    if not ANTHROPIC_API_KEY:
        return recommendations[pred]

    try:
        import anthropic
        import json as _json

        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        prompt = (
            f"You are a clinical ophthalmology assistant. Generate 2-4 concise clinical "
            f"recommendations based on this diabetic retinopathy screening result.\n\n"
            f"Diagnosis: {severity_map[pred]} (Stage {pred}/4)\n"
            f"Clinical findings: {clinical_description[pred]}\n"
            f"Risk level: {risk_level[pred]}\n"
            f"AI confidence: {round(confidence * 100, 1)}%\n"
            f"Follow-up timeline: {followup_timeline[pred]}\n"
            f"Referral required: {'Yes' if referral_required[pred] else 'No'} ({referral_urgency})\n\n"
            f"Return ONLY a JSON array of 2-4 short action strings (under 15 words each). "
            f"Example: [\"Annual dilated eye exam.\", \"Optimize HbA1c and blood pressure control.\"]"
        )

        message = client.messages.create(
            model="claude-haiku-4-5",
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        text = message.content[0].text.strip()
        recs = _json.loads(text)
        if isinstance(recs, list) and recs and all(isinstance(r, str) for r in recs):
            return recs
    except Exception as e:
        _log(f"⚠️ AI recommendations unavailable, using defaults: {e}")

    return recommendations[pred]


def _generate_glaucoma_ai_recommendations(pred: int, confidence: float) -> list:
    """Call Claude to generate glaucoma-specific recommendations. Falls back to hardcoded."""
    if not ANTHROPIC_API_KEY:
        return glaucoma_recommendations[pred]

    try:
        import anthropic
        import json as _json

        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        prompt = (
            f"You are a clinical ophthalmology assistant. Generate 2-4 concise clinical "
            f"recommendations based on this glaucoma screening result.\n\n"
            f"Diagnosis: {glaucoma_label_map[pred]}\n"
            f"Clinical findings: {glaucoma_clinical_description[pred]}\n"
            f"Risk level: {glaucoma_risk_level[pred]}\n"
            f"AI confidence: {round(confidence * 100, 1)}%\n"
            f"Follow-up timeline: {glaucoma_followup_timeline[pred]}\n"
            f"Referral required: {'Yes' if glaucoma_referral_required[pred] else 'No'}\n\n"
            f"Return ONLY a JSON array of 2-4 short action strings (under 15 words each). "
            f"Example: [\"Refer to ophthalmologist urgently.\", \"Measure intraocular pressure.\"]"
        )

        message = client.messages.create(
            model="claude-haiku-4-5",
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        text = message.content[0].text.strip()
        recs = _json.loads(text)
        if isinstance(recs, list) and recs and all(isinstance(r, str) for r in recs):
            return recs
    except Exception as e:
        _log(f"⚠️ Glaucoma AI recommendations unavailable, using defaults: {e}")

    return glaucoma_recommendations[pred]


# -------------------
# Lazy-loaded globals
# -------------------
clf: Any = None
scaler: Any = None
glaucoma_clf: Any = None
glaucoma_scaler: Any = None
glaucoma_resnet: Any = None   # ResNet18 feature extractor for glaucoma
# Either the string literal "remote" or a local RETFoundExtractor instance.
extractor: Optional[Union[str, Any]] = None
glaucoma_model_available: bool = False


def _log(msg: str):
    # Render can buffer stdout; force flush so logs appear immediately.
    print(msg, flush=True)


def _extract_features_remote(pil_image: Image.Image) -> np.ndarray:
    if not RETFOUND_REMOTE_URL:
        raise RuntimeError(
            "RETFOUND_REMOTE_URL is not set. On Render Free tier, RETFound must be offloaded."
        )

    headers = {}
    if RETFOUND_REMOTE_TOKEN:
        headers["Authorization"] = f"Bearer {RETFOUND_REMOTE_TOKEN}"

    import io

    buf = io.BytesIO()
    pil_image.save(buf, format="JPEG", quality=95)
    buf.seek(0)

    url = f"{RETFOUND_REMOTE_URL}/extract"
    _log(f"🌐 Calling remote feature extractor: {url}")
    resp = requests.post(
        url,
        headers=headers,
        files={"file": ("image.jpg", buf, "image/jpeg")},
        timeout=RETFOUND_REMOTE_TIMEOUT_S,
    )
    resp.raise_for_status()
    data = resp.json()
    feats = data.get("features")
    if not isinstance(feats, list) or not feats:
        raise RuntimeError(f"Remote extractor returned invalid payload keys={list(data.keys())}")
    return np.asarray(feats, dtype=np.float32)


def _load_local_extractor():
    from src.models.retfound import RETFoundLoader
    from src.utils.feature_extractor import RETFoundExtractor

    if WEIGHTS_PATH.exists():
        _log(f"📁 Using local RETFound weights: {WEIGHTS_PATH}")
        loader = RETFoundLoader(weights_path=str(WEIGHTS_PATH), device="cpu")
    elif RETFOUND_HF_REPO_ID and RETFOUND_HF_FILENAME:
        _log(
            "⬇️ Local RETFound weights not found; downloading from "
            f"{RETFOUND_HF_REPO_ID}/{RETFOUND_HF_FILENAME}"
        )
        loader = RETFoundLoader(
            repo_id=RETFOUND_HF_REPO_ID,
            filename=RETFOUND_HF_FILENAME,
            device="cpu",
        )
    else:
        raise RuntimeError(
            "Local RETFound fallback is enabled, but no checkpoint is available. "
            "Set RETFOUND_REMOTE_URL, place weights at "
            f"{WEIGHTS_PATH}, or configure RETFOUND_HF_REPO_ID and "
            "RETFOUND_HF_FILENAME."
        )

    return RETFoundExtractor(loader.load())


def _extract_features_local(pil_image: Image.Image) -> np.ndarray:
    if extractor is None or extractor == "remote":
        raise RuntimeError("Local RETFound extractor is not initialized.")
    local_extractor = cast(Any, extractor)
    return np.asarray(local_extractor.extract(pil_image), dtype=np.float32)


def _extract_features(pil_image: Image.Image) -> np.ndarray:
    if extractor == "remote":
        return _extract_features_remote(pil_image)
    return _extract_features_local(pil_image)


def _init_retfound_extractor():
    if RETFOUND_REMOTE_URL:
        _log(f"✅ Using remote RETFound feature extractor: {RETFOUND_REMOTE_URL}")
        return "remote"

    if IS_RENDER and not ALLOW_LOCAL_RETF0UND_ON_RENDER:
        raise RuntimeError(
            "RETFOUND_REMOTE_URL is not set. On Render Free tier (512MB), "
            "RETFound must be offloaded to a remote extractor service. "
            "Set RETFOUND_REMOTE_URL (and optional RETFOUND_REMOTE_TOKEN), "
            "or set ALLOW_LOCAL_RETFOUND_ON_RENDER=1 if you know your instance has enough RAM."
        )

    _log("🧠 RETFOUND_REMOTE_URL not set; falling back to local RETFound extractor")
    t_ret = time.time()
    local = _load_local_extractor()
    _log(f"✅ Local RETFound extractor loaded in {time.time() - t_ret:.2f}s")
    return local


def load_models():
    """
    Load models only once (lazy loading).
    On Render, keep startup fast by loading on first request.
    """
    global clf, scaler, extractor, glaucoma_clf, glaucoma_scaler, glaucoma_resnet, glaucoma_model_available

    if clf is None or extractor is None:
        t0 = time.time()
        _log("🚀 Loading models...")

        # Avoid OpenMP/BLAS oversubscription/hangs on small instances.
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

        # If something hangs, dump stack traces to logs periodically.
        # (Helps pinpoint whether we're stuck importing sklearn, reading files, etc.)
        try:
            faulthandler.enable(all_threads=True)
            faulthandler.dump_traceback_later(120, repeat=True)
        except Exception:
            pass

        _log("🐍 Importing ML modules...")
        t_imp = time.time()
        # Import only what we need for sklearn inference.
        _log(f"🐍 Imports completed in {time.time() - t_imp:.2f}s")

        # Load ML components
        try:
            clf_size = MODEL_PATH.stat().st_size
        except Exception:
            clf_size = None
        _log(
            f"📦 Loading classifier from {MODEL_PATH}"
            + (f" ({clf_size/1024/1024:.1f} MB)" if clf_size is not None else "")
        )
        _log("📦 Importing scikit-learn (needed for unpickling)...")
        t_skl = time.time()
        import sklearn  # noqa: F401
        _log(f"✅ scikit-learn import done in {time.time() - t_skl:.2f}s")

        def _patch_classifier(obj: Any) -> Any:
            # Patch minimal attributes for runtime safety across sklearn pickle versions.
            if hasattr(obj, "__class__") and obj.__class__.__name__ == "LogisticRegression":
                if not hasattr(obj, "multi_class"):
                    setattr(obj, "multi_class", "multinomial")
            return obj

        t_clf = time.time()
        clf = _patch_classifier(joblib.load(MODEL_PATH))
        _log(f"✅ Classifier loaded in {time.time() - t_clf:.2f}s")

        try:
            scaler_size = SCALER_PATH.stat().st_size
        except Exception:
            scaler_size = None
        _log(
            f"📦 Loading scaler from {SCALER_PATH}"
            + (f" ({scaler_size/1024/1024:.1f} MB)" if scaler_size is not None else "")
        )
        t_scaler = time.time()
        scaler = joblib.load(SCALER_PATH)
        _log(f"✅ Scaler loaded in {time.time() - t_scaler:.2f}s")

        extractor = _init_retfound_extractor()

        # Glaucoma — prefer remote endpoint (production), fall back to local model (dev)
        if GLAUCOMA_REMOTE_URL:
            glaucoma_clf = {"type": "remote"}
            glaucoma_scaler = None
            glaucoma_resnet = None
            glaucoma_model_available = True
            _log(f"✅ Glaucoma: using remote endpoint {GLAUCOMA_REMOTE_URL}/predict_glaucoma")

        elif GLAUCOMA_E2E_PATH.exists():
            _log("📦 Loading fine-tuned ResNet18 glaucoma model (local)...")
            t_glc = time.time()
            import torch
            import torch.nn as nn
            import torchvision.models as tv_models
            checkpoint = torch.load(GLAUCOMA_E2E_PATH, map_location="cpu", weights_only=False)
            _resnet = tv_models.resnet18(weights=None)
            _resnet.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, 2))
            _resnet.load_state_dict(checkpoint["model_state_dict"])
            _resnet.eval()
            glaucoma_resnet = _resnet
            glaucoma_clf = {
                "type": "e2e",
                "threshold": float(checkpoint.get("threshold", 0.788)),
                "val_auc": float(checkpoint.get("val_auc", 0.0)),
            }
            glaucoma_scaler = None
            glaucoma_model_available = True
            val_auc = checkpoint.get("val_auc", 0.0)
            thr = checkpoint.get("threshold", 0.788)
            _log(f"✅ Glaucoma local model loaded (AUC={val_auc:.3f}, threshold={thr:.3f}) in {time.time() - t_glc:.2f}s")

        else:
            glaucoma_model_available = False
            _log("ℹ️  No glaucoma model — skipping (set GLAUCOMA_REMOTE_URL or run train_glaucoma_e2e.py)")

        _log(f"✅ Models loaded successfully in {time.time() - t0:.2f}s")


# -------------------
# Prediction function
# -------------------
def run_prediction(image_path: str):
    try:
        t0 = time.time()
        # Ensure models are loaded
        load_models()

        # Load image
        _log("🖼️ Reading input image...")
        img = Image.open(image_path).convert("RGB")

        # Feature extraction
        _log("🧬 Extracting features...")
        t_feat = time.time()
        features = _extract_features(img)
        _log(f"🧬 Feature extraction done in {time.time() - t_feat:.2f}s")
        features = np.array(features).flatten().reshape(1, -1)
        features_scaled = cast(Any, scaler).transform(features)

        # --- Diabetic Retinopathy prediction ---
        _log("🔮 Running DR classifier...")
        pred = int(cast(Any, clf).predict(features_scaled)[0])
        proba = cast(Any, clf).predict_proba(features_scaled)[0]
        confidence = float(proba[pred])

        ranked_probs = sorted(
            [
                {
                    "stage": i,
                    "label": severity_map[i],
                    "probability": float(round(proba[i], 4)),
                    "is_prediction": i == pred
                }
                for i in range(len(proba))
            ],
            key=lambda x: x["probability"],
            reverse=True
        )
        differential = next((r for r in ranked_probs if r["stage"] != pred), None)

        referral_urgency = "NOT REQUIRED"
        if pred == 4:
            referral_urgency = "IMMEDIATE"
        elif pred == 3:
            referral_urgency = "URGENT"
        elif pred == 2:
            referral_urgency = "ROUTINE"

        dr_result = {
            "diagnosis": {
                "predicted_stage": pred,
                "predicted_label": severity_map[pred],
                "risk_level": risk_level[pred],
                "clinical_summary": clinical_description[pred],
            },
            "confidence": {
                "score": round(confidence, 4),
                "percentage": round(confidence * 100, 1),
                "low_confidence_flag": confidence < CONFIDENCE_THRESHOLD,
                "interpretation": (
                    "Low confidence — manual review recommended."
                    if confidence < CONFIDENCE_THRESHOLD
                    else "Confident prediction."
                )
            },
            "probabilities": {
                "by_stage": {severity_map[i]: float(round(proba[i], 4)) for i in range(len(proba))},
                "ranked": ranked_probs,
                "differential_diagnosis": (
                    {"stage": differential["stage"], "label": differential["label"],
                     "probability": differential["probability"]}
                    if differential else None
                )
            },
            "clinical_guidance": {
                "recommendations": _generate_ai_recommendations(pred, confidence, referral_urgency),
                "followup_timeline": followup_timeline[pred],
                "referral_required": referral_required[pred],
                "referral_urgency": referral_urgency
            },
            "alerts": {
                "critical": pred == 4,
                "urgent": pred == 3,
                "low_confidence": confidence < CONFIDENCE_THRESHOLD,
                "requires_immediate_action": pred >= 3
            }
        }

        # --- Glaucoma prediction (only if model is loaded) ---
        # Isolated in its own try/except so a glaucoma failure (e.g. remote
        # endpoint down) never discards the diabetic-retinopathy result.
        glaucoma_result = None
        if glaucoma_model_available and glaucoma_clf is not None:
          try:
            _log("🔮 Running glaucoma classifier...")

            if isinstance(glaucoma_clf, dict) and glaucoma_clf.get("type") == "remote":
                # Call remote HuggingFace Space endpoint
                import io as _io
                buf = _io.BytesIO()
                img.save(buf, format="JPEG", quality=95)
                buf.seek(0)
                headers = {}
                if RETFOUND_REMOTE_TOKEN:
                    headers["Authorization"] = f"Bearer {RETFOUND_REMOTE_TOKEN}"
                resp = requests.post(
                    f"{GLAUCOMA_REMOTE_URL}/predict_glaucoma",
                    headers=headers,
                    files={"file": ("image.jpg", buf, "image/jpeg")},
                    timeout=RETFOUND_REMOTE_TIMEOUT_S,
                )
                resp.raise_for_status()
                remote_data = resp.json()
                g_pred = int(remote_data["detected"])
                g_proba = [
                    float(remote_data["probability_normal"]),
                    float(remote_data["probability_glaucoma"]),
                ]

            elif isinstance(glaucoma_clf, dict) and glaucoma_clf.get("type") == "e2e":
                # Local fine-tuned ResNet18
                import torch
                import torchvision.transforms as T
                _tf = T.Compose([
                    T.Resize((224, 224)),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
                with torch.no_grad():
                    logits = cast(Any, glaucoma_resnet)(_tf(img).unsqueeze(0))
                    g_proba_t = torch.softmax(logits, dim=1).squeeze()
                    g_proba = g_proba_t.numpy().astype("float32").tolist()
                threshold = glaucoma_clf["threshold"]
                g_pred = int(g_proba[1] >= threshold)

            else:
                # Sklearn pipeline fallback
                import torch
                import torchvision.transforms as T
                _tf = T.Compose([
                    T.Resize((224, 224)),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
                with torch.no_grad():
                    g_raw = cast(Any, glaucoma_resnet)(_tf(img).unsqueeze(0)).squeeze().numpy().astype("float32")
                g_raw = g_raw.reshape(1, -1)
                g_features_scaled = cast(Any, glaucoma_scaler).transform(g_raw)
                g_pred = int(cast(Any, glaucoma_clf).predict(g_features_scaled)[0])
                g_proba = cast(Any, glaucoma_clf).predict_proba(g_features_scaled)[0].tolist()

            g_confidence = float(g_proba[g_pred])

            glaucoma_result = {
                "diagnosis": {
                    "predicted_label": glaucoma_label_map[g_pred],
                    "detected": bool(g_pred == 1),
                    "risk_level": glaucoma_risk_level[g_pred],
                    "clinical_summary": glaucoma_clinical_description[g_pred],
                },
                "confidence": {
                    "score": round(g_confidence, 4),
                    "percentage": round(g_confidence * 100, 1),
                    "low_confidence_flag": g_confidence < CONFIDENCE_THRESHOLD,
                    "interpretation": (
                        "Low confidence — manual review recommended."
                        if g_confidence < CONFIDENCE_THRESHOLD
                        else "Confident prediction."
                    )
                },
                "probabilities": {
                    "normal": float(round(g_proba[0], 4)),
                    "glaucoma": float(round(g_proba[1], 4)),
                },
                "clinical_guidance": {
                    "recommendations": _generate_glaucoma_ai_recommendations(g_pred, g_confidence),
                    "followup_timeline": glaucoma_followup_timeline[g_pred],
                    "referral_required": glaucoma_referral_required[g_pred],
                },
                "alerts": {
                    "glaucoma_detected": g_pred == 1,
                    "low_confidence": g_confidence < CONFIDENCE_THRESHOLD,
                    "requires_immediate_action": g_pred == 1
                }
            }
          except Exception as ge:
            # Non-fatal: keep the DR result even if glaucoma screening fails.
            _log(f"⚠️ Glaucoma screening failed, continuing with DR only: {ge}")
            glaucoma_result = None

        # --- Combined response ---
        any_critical = dr_result["alerts"]["critical"] or (
            glaucoma_result is not None and glaucoma_result["alerts"]["glaucoma_detected"]
        )
        any_urgent = dr_result["alerts"]["urgent"]

        return {
            "image": os.path.basename(image_path),
            "timestamp": datetime.now().isoformat(),
            "runtime_seconds": round(time.time() - t0, 3),

            "diseases": {
                "diabetic_retinopathy": dr_result,
                "glaucoma": glaucoma_result,
            },

            "summary": {
                "diseases_screened": (
                    ["diabetic_retinopathy", "glaucoma"]
                    if glaucoma_result is not None
                    else ["diabetic_retinopathy"]
                ),
                "any_critical_finding": any_critical,
                "any_urgent_finding": any_urgent,
                "overall_referral_required": (
                    dr_result["clinical_guidance"]["referral_required"]
                    or (glaucoma_result is not None and glaucoma_result["clinical_guidance"]["referral_required"])
                )
            }
        }

    except Exception as e:
        _log(f"❌ Prediction error: {e}")
        return {
            "error": str(e),
            "image": os.path.basename(str(image_path)),
            "timestamp": datetime.now().isoformat(),
        }


# -------------------
# CLI support
# -------------------
if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
    else:
        result = run_prediction(sys.argv[1])
        print(json.dumps(result, indent=2))