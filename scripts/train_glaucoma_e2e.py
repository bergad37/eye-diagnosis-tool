"""
Fine-tune ResNet18 end-to-end for glaucoma detection.
Trains on G1020 + ORIGA + REFUGE (800 images with index.json labels).

Usage:
    python scripts/train_glaucoma_e2e.py

Output:
    models/glaucoma_resnet18.pth   (fine-tuned model + calibrated threshold)
"""

import csv
import json
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import roc_auc_score, classification_report, roc_curve
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = BASE_DIR / "archive"
MODEL_OUT = BASE_DIR / "models" / "glaucoma_resnet18.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 25
BATCH_SIZE = 16
LR = 5e-5          # lower LR to reduce overfitting
PATIENCE = 5        # early stopping: stop if AUC doesn't improve for 5 epochs
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)


TRAIN_TRANSFORM = T.Compose([
    T.Resize((256, 256)),
    T.RandomCrop(224),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    T.RandomRotation(20),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

VAL_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class GlaucomaDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def load_samples():
    samples = []

    # G1020
    g1020_dir = ARCHIVE_DIR / "G1020" / "Images_Square"
    g1020_csv = ARCHIVE_DIR / "G1020" / "G1020.csv"
    if g1020_csv.exists():
        before = len(samples)
        with open(g1020_csv, newline="") as f:
            for row in csv.DictReader(f):
                p = g1020_dir / row["imageID"]
                if p.exists():
                    samples.append((p, int(row["binaryLabels"])))
        added = samples[before:]
        n, g = sum(1 for _, l in added if l == 0), sum(1 for _, l in added if l == 1)
        print(f"  G1020:  {len(added):4d} images — Normal: {n}, Glaucoma: {g}")

    # ORIGA
    origa_dir = ARCHIVE_DIR / "ORIGA" / "Images_Square"
    origa_csv = ARCHIVE_DIR / "ORIGA" / "origa_info.csv"
    if origa_csv.exists():
        before = len(samples)
        with open(origa_csv, newline="") as f:
            for row in csv.DictReader(f):
                img_name = Path(row["Image"]).name
                p = origa_dir / img_name
                if p.exists():
                    samples.append((p, int(row["Label"])))
        added = samples[before:]
        n, g = sum(1 for _, l in added if l == 0), sum(1 for _, l in added if l == 1)
        print(f"  ORIGA:  {len(added):4d} images — Normal: {n}, Glaucoma: {g}")

    # REFUGE train + val
    for split in ["train", "val"]:
        split_dir = ARCHIVE_DIR / "REFUGE" / split
        index_path = split_dir / "index.json"
        images_dir = split_dir / "Images"
        if not index_path.exists() or not images_dir.exists():
            continue
        before = len(samples)
        with open(index_path) as f:
            index = json.load(f)
        for entry in index.values():
            img_name = entry["ImgName"]
            label = int(entry["Label"])
            p = images_dir / img_name
            if p.exists():
                samples.append((p, label))
        added = samples[before:]
        n, g = sum(1 for _, l in added if l == 0), sum(1 for _, l in added if l == 1)
        print(f"  REFUGE {split}: {len(added):3d} images — Normal: {n}, Glaucoma: {g}")

    return samples


def split_samples(samples, val_ratio=0.2):
    normal = [s for s in samples if s[1] == 0]
    glaucoma = [s for s in samples if s[1] == 1]
    np.random.shuffle(normal)
    np.random.shuffle(glaucoma)
    n_val_n = int(len(normal) * val_ratio)
    n_val_g = int(len(glaucoma) * val_ratio)
    val = normal[:n_val_n] + glaucoma[:n_val_g]
    train = normal[n_val_n:] + glaucoma[n_val_g:]
    np.random.shuffle(train)
    np.random.shuffle(val)
    return train, val


def make_weighted_sampler(samples):
    labels = np.array([s[1] for s in samples])
    counts = np.bincount(labels)
    weights_per_class = 1.0 / counts
    sample_weights = torch.tensor([weights_per_class[l] for l in labels], dtype=torch.float)
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


def build_model():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    # Freeze layers 1-3, fine-tune only layer4 + fc (reduces overfitting)
    for name, param in model.named_parameters():
        if not (name.startswith("layer4") or name.startswith("fc")):
            param.requires_grad = False
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, 2))
    return model.to(DEVICE)


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            pred = model(imgs).argmax(1)
            correct += (pred == labels).sum().item()
        total_loss += loss.item() * len(imgs)
        n += len(imgs)
    return total_loss / n, correct / n


@torch.no_grad()
def eval_epoch(model, loader):
    model.eval()
    all_probs, all_labels = [], []
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE)
        probs = torch.softmax(model(imgs), dim=1)[:, 1].cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.numpy())
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    auc = roc_auc_score(all_labels, all_probs)
    return auc, all_probs, all_labels


def find_best_threshold(labels, probs):
    """Youden's J: threshold that maximises sensitivity + specificity - 1."""
    fpr, tpr, thresholds = roc_curve(labels, probs)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    return float(thresholds[best_idx]), float(tpr[best_idx]), float(1 - fpr[best_idx])


def main():
    print(f"\n📁 Loading dataset...")
    samples = load_samples()
    if not samples:
        print("❌ No images found.")
        sys.exit(1)

    train_samples, val_samples = split_samples(samples)
    total_n = sum(1 for _, l in samples if l == 0)
    total_g = sum(1 for _, l in samples if l == 1)
    print(f"\n📊 Total: {len(samples)} — Normal: {total_n}, Glaucoma: {total_g}")
    print(f"   Train: {len(train_samples)}  |  Val: {len(val_samples)}")
    print(f"🖥️  Device: {DEVICE}\n")

    train_ds = GlaucomaDataset(train_samples, TRAIN_TRANSFORM)
    val_ds = GlaucomaDataset(val_samples, VAL_TRANSFORM)

    sampler = make_weighted_sampler(train_samples)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = build_model()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"🔧 Fine-tuning ResNet18 — trainable: {trainable:,} params")
    print(f"   Early stopping patience: {PATIENCE} epochs\n")

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    labels_arr = np.array([s[1] for s in train_samples])
    counts = np.bincount(labels_arr)
    class_weights = torch.tensor(len(labels_arr) / (2.0 * counts), dtype=torch.float).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_auc = 0.0
    best_state = None
    best_probs = None
    best_labels = None
    no_improve = 0

    print(f"{'Epoch':>5} {'Train Loss':>11} {'Train Acc':>10} {'Val AUC':>9}")
    print("-" * 42)

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion)
        val_auc, val_probs, val_labels = eval_epoch(model, val_loader)
        scheduler.step()

        marker = " ✓" if val_auc > best_auc else ""
        print(f"{epoch:>5}   {tr_loss:>9.4f}   {tr_acc:>8.3f}   {val_auc:>7.4f}{marker}")

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_probs = val_probs.copy()
            best_labels = val_labels.copy()
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"\n⏹  Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                break

    # Optimal threshold from best checkpoint
    threshold, sensitivity, specificity = find_best_threshold(best_labels, best_probs)
    preds = (best_probs >= threshold).astype(int)

    print(f"\n🏆 Best Val ROC-AUC: {best_auc:.4f}")
    print(f"📐 Optimal threshold: {threshold:.3f}  →  Sensitivity: {sensitivity:.3f}, Specificity: {specificity:.3f}")
    print(f"\n📊 Classification report at optimal threshold:")
    print(classification_report(best_labels, preds, target_names=["Normal", "Glaucoma"]))

    if best_auc < 0.70:
        print("⚠️  AUC < 0.70 — model has limited accuracy for clinical use.")
        print("   To improve: add more labeled glaucoma images (aim for 1,000+ glaucoma cases)")
    elif best_auc < 0.80:
        print("✔  AUC 0.70-0.80 — acceptable screening tool with human oversight")
    else:
        print("✅ AUC > 0.80 — good screening performance")

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": best_state,
        "val_auc": best_auc,
        "threshold": threshold,
        "arch": "resnet18_finetune",
    }, MODEL_OUT)
    print(f"\n✅ Saved → {MODEL_OUT}")
    print(f"   The app will automatically use this model + threshold={threshold:.3f}")


if __name__ == "__main__":
    main()
