"""
Extract ResNet18 features from G1020 + ORIGA glaucoma datasets.

Uses a local ResNet18 (ImageNet pretrained) — NOT the remote RETFound service.
RETFound is DR-specialized and has no discriminative power for glaucoma.
ResNet18 is a general vision model that captures optic disc structure better.

Usage:
    python scripts/extract_glaucoma_features.py

Input:
    archive/G1020/Images_Square/  + archive/G1020/G1020.csv
    archive/ORIGA/Images_Square/  + archive/ORIGA/origa_info.csv

Output:
    data/glaucoma_features.npz  (X=features shape [N,512], y=labels 0=normal 1=glaucoma)
"""

import csv
import sys
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from pathlib import Path
from PIL import Image
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = BASE_DIR / "archive"
OUTPUT_PATH = BASE_DIR / "data" / "glaucoma_features.npz"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Standard ImageNet normalization
TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_extractor():
    """ResNet18 with the classification head removed — outputs 512-dim features."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()
    model.eval()
    return model.to(DEVICE)


@torch.no_grad()
def extract(model, img_path: Path) -> np.ndarray:
    img = Image.open(img_path).convert("RGB")
    tensor = TRANSFORM(img).unsqueeze(0).to(DEVICE)
    feats = model(tensor)
    return feats.squeeze().cpu().numpy().astype(np.float32)


def load_g1020():
    images_dir = ARCHIVE_DIR / "G1020" / "Images_Square"
    csv_path = ARCHIVE_DIR / "G1020" / "G1020.csv"
    if not csv_path.exists():
        print(f"⚠️  G1020.csv not found, skipping G1020")
        return []
    samples = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            p = images_dir / row["imageID"]
            if p.exists():
                samples.append((p, int(row["binaryLabels"])))
    n = sum(1 for _, l in samples if l == 0)
    g = sum(1 for _, l in samples if l == 1)
    print(f"  G1020: {len(samples)} images — Normal: {n}, Glaucoma: {g}")
    return samples


def load_origa():
    images_dir = ARCHIVE_DIR / "ORIGA" / "Images_Square"
    csv_path = ARCHIVE_DIR / "ORIGA" / "origa_info.csv"
    if not csv_path.exists():
        print(f"⚠️  origa_info.csv not found, skipping ORIGA")
        return []
    samples = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            img_name = Path(row["Image"]).name
            p = images_dir / img_name
            if p.exists():
                samples.append((p, int(row["Label"])))
    n = sum(1 for _, l in samples if l == 0)
    g = sum(1 for _, l in samples if l == 1)
    print(f"  ORIGA: {len(samples)} images — Normal: {n}, Glaucoma: {g}")
    return samples


def main():
    print("📁 Loading dataset index...")
    samples = load_g1020() + load_origa()

    if not samples:
        print("❌ No images found. Check that archive/G1020 and archive/ORIGA exist.")
        sys.exit(1)

    total_n = sum(1 for _, l in samples if l == 0)
    total_g = sum(1 for _, l in samples if l == 1)
    print(f"\n📊 Combined: {len(samples)} images — Normal: {total_n}, Glaucoma: {total_g}")
    print(f"🖥️  Device: {DEVICE}")
    print("🔧 Building ResNet18 feature extractor (ImageNet pretrained)...")

    model = build_extractor()
    print(f"✅ ResNet18 loaded  (outputs 512-dim features)\n")

    features_list, labels_list, failed = [], [], []

    for img_path, label in tqdm(samples, desc="Extracting features"):
        try:
            feats = extract(model, img_path)
            features_list.append(feats)
            labels_list.append(label)
        except Exception as e:
            print(f"\n⚠️  Skipping {img_path.name}: {e}")
            failed.append(str(img_path))

    if not features_list:
        print("❌ No features extracted.")
        sys.exit(1)

    X = np.stack(features_list)
    y = np.array(labels_list, dtype=np.int64)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT_PATH, X=X, y=y)

    print(f"\n✅ Saved {X.shape[0]} samples → {OUTPUT_PATH}")
    print(f"   Feature shape: {X.shape}")
    print(f"   Final — Normal: {int((y==0).sum())}, Glaucoma: {int((y==1).sum())}")
    if failed:
        print(f"⚠️  Skipped {len(failed)} images")


if __name__ == "__main__":
    main()
