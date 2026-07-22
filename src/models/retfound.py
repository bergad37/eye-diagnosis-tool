import sys
from pathlib import Path
import torch
import os

from huggingface_hub import hf_hub_download
from .retfound_arch import build_retfound_model
from typing import Optional

# Add project/src folder to Python path
sys.path.append(str(Path(__file__).resolve().parent.parent))


def _load_encoder_into_backbone(model, state_dict) -> None:
    """Load a bare MAE ViT-Large encoder state dict into ``model.backbone``.

    The RETFound "clean" checkpoint stores bare ViT keys (``cls_token``,
    ``blocks.0.…``) plus MAE decoder artifacts, while the model wraps the ViT
    as a ``backbone`` submodule. Loading the raw dict into the whole model with
    ``strict=False`` silently matches nothing and leaves the backbone random.
    Drop the decoder/mask keys, remap ``norm.*`` → ``fc_norm.*`` (timm
    ``global_pool='avg'``), load into ``model.backbone`` and hard-fail on any
    missing/unexpected key so this can never silently regress again.
    """
    encoder_state = {}
    for key, value in state_dict.items():
        if key.startswith("decoder_") or key == "mask_token":
            continue
        if key == "norm.weight":
            key = "fc_norm.weight"
        elif key == "norm.bias":
            key = "fc_norm.bias"
        encoder_state[key] = value

    result = model.backbone.load_state_dict(encoder_state, strict=False)
    missing = list(result.missing_keys)
    unexpected = list(result.unexpected_keys)
    if missing or unexpected:
        raise RuntimeError(
            "RETFound checkpoint did not load cleanly into the backbone; "
            "the extractor would run on random weights. "
            f"missing={missing[:8]} unexpected={unexpected[:8]}"
        )


class RETFoundLoader:
    def __init__(
        self,
        device: str = "cpu",
       weights_path: Optional[str] = None,
        repo_id: Optional[str] = None,
        filename: Optional[str] = None,
    ):
        self.device = device
        self.weights_path = weights_path
        self.repo_id = repo_id
        self.filename = filename
        self.model = None

    def load(self):
        print("🚀 Loading RETFound model...", flush=True)

        # ✅ Decide source
        if self.weights_path:
            print(f"📁 Loading RETFound weights from local file: {self.weights_path}", flush=True)
            weights_path = self.weights_path

        elif self.repo_id and self.filename:
            print(f"⬇️ Downloading RETFound weights from Hugging Face: {self.repo_id}/{self.filename}", flush=True)
            weights_path = hf_hub_download(
                repo_id=self.repo_id,
                filename=self.filename,
            )
            print(f"✅ Download complete: {weights_path}", flush=True)

        else:
            raise ValueError(
                "Provide either weights_path OR (repo_id + filename)"
            )

        # ✅ Build model
        # Avoid extra timm pretrained download; we load our own checkpoint.
        # Deterministic build (defense in depth) so any parameter not covered
        # by the checkpoint is reproducible across processes.
        torch.manual_seed(0)
        model = build_retfound_model(pretrained=False)

        print("📦 Loading checkpoint with torch.load...", flush=True)
        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=False)

        state_dict = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint

        _load_encoder_into_backbone(model, state_dict)

        model.to(self.device)
        model.eval()

        self.model = model

        print("✅ Model loaded successfully", flush=True)
        return model