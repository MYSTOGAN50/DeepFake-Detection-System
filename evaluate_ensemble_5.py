import os
import csv
import time
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import (
    mobilenet_v3_small,
    mobilenet_v3_large,
    resnet50,
    efficientnet_b0,
    convnext_tiny,
)
import torch_directml
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATA_DIR = r"H:\Project_D\deepfakefusion_v2_sixsource_dataset"
BATCH_SIZE = 16
IMAGE_SIZE = 224
NUM_WORKERS = 0
THRESHOLD = 0.50
REVIEW_LOW = 0.35
REVIEW_HIGH = 0.65

ACTIVE_MODELS = [
    "mobilenet_v3_small",
    "mobilenet_v3_large",
    "resnet50",
    "efficientnet_b0",
    "convnext_tiny",
]

CHECKPOINTS = {
    "mobilenet_v3_small": "best_mobilenetv3_small_deepfake.pth",
    "mobilenet_v3_large": "best_mobilenetv3_large_deepfake.pth",
    "resnet50": "best_resnet50_deepfake.pth",
    "efficientnet_b0": "best_efficientnet_b0_deepfake.pth",
    "convnext_tiny": "best_convnext_tiny_deepfake.pth",
}

OUT_CSV = "ensemble_5_test_predictions.csv"


def map_targets_real_is_one(target):
    # ImageFolder alphabetical order: 'fake' -> 0, 'real' -> 1
    return int(target)


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
    return checkpoint


def build_model(name, ckpt_path, device):
    if name == "mobilenet_v3_small":
        model = mobilenet_v3_small(weights=None)
        model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, 1)
    elif name == "mobilenet_v3_large":
        model = mobilenet_v3_large(weights=None)
        model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, 1)
    elif name == "resnet50":
        model = resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, 1)
    elif name == "efficientnet_b0":
        model = efficientnet_b0(weights=None)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 1)
    elif name == "convnext_tiny":
        model = convnext_tiny(weights=None)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 1)
    else:
        raise ValueError(f"Unsupported model name: {name}")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "class_to_idx" in checkpoint:
        print(f"   [{name}] class_to_idx in checkpoint: {checkpoint['class_to_idx']}")

    state_dict = extract_state_dict(checkpoint)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def main():
    device = torch_directml.device(0)
    print(f"Using Device: {device}")

    eval_transforms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    test_dataset = datasets.ImageFolder(
        root=os.path.join(DATA_DIR, "test"),
        transform=eval_transforms,
        target_transform=map_targets_real_is_one,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )

    models = {}
    for name in ACTIVE_MODELS:
        ckpt_path = CHECKPOINTS[name]
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Missing checkpoint for {name}: {ckpt_path}")
        print(f"Loading {name} from {ckpt_path}...")
        models[name] = build_model(name, ckpt_path, device)

    print(f"\nTest Images: {len(test_dataset)} | Batches: {len(test_loader)}")
    print(f"Ensemble Models ({len(ACTIVE_MODELS)}): {', '.join(ACTIVE_MODELS)}")

    all_labels = []
    all_soft_preds = []
    all_decisive_labels = []
    all_decisive_preds = []
    per_model_probs = {name: [] for name in ACTIVE_MODELS}
    rows_to_save = []

    start_time = time.time()

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(tqdm(test_loader, desc="Evaluating 5-Model Ensemble")):
            images = images.to(device)
            batch_probs = {}

            for name in ACTIVE_MODELS:
                logits = models[name](images)
                probs_real = torch.sigmoid(logits).squeeze(1).cpu()
                batch_probs[name] = probs_real
                per_model_probs[name].extend(probs_real.tolist())

            stacked = torch.stack([batch_probs[name] for name in ACTIVE_MODELS], dim=0)
            avg_probs = stacked.mean(dim=0)
            soft_preds = (avg_probs >= THRESHOLD).long()

            # Check unanimous binary agreement across all active models
            bin_votes = torch.stack(
                [(batch_probs[name] >= THRESHOLD).long() for name in ACTIVE_MODELS], dim=0
            )
            unanimous = (bin_votes == bin_votes[0:1]).all(dim=0)

            labels_list = labels.tolist()
            avg_probs_list = avg_probs.tolist()
            soft_preds_list = soft_preds.tolist()
            unanimous_list = unanimous.tolist()

            for i in range(len(labels_list)):
                p_avg = avg_probs_list[i]
                is_unan = unanimous_list[i]
                in_review_band = REVIEW_LOW <= p_avg <= REVIEW_HIGH

                if is_unan and not in_review_band:
                    status = "DECISIVE"
                    all_decisive_labels.append(labels_list[i])
                    all_decisive_preds.append(soft_preds_list[i])
                else:
                    status = "REVIEW"

                global_idx = batch_idx * BATCH_SIZE + i
                img_path, _ = test_dataset.samples[global_idx]
                row = {
                    "image": os.path.basename(img_path),
                    "actual": labels_list[i],
                    "avg_p_real": round(p_avg, 6),
                    "soft_pred": soft_preds_list[i],
                    "status": status,
                }
                for name in ACTIVE_MODELS:
                    row[f"p_real_{name}"] = round(batch_probs[name][i].item(), 6)
                rows_to_save.append(row)

            all_labels.extend(labels_list)
            all_soft_preds.extend(soft_preds_list)

    elapsed_min = (time.time() - start_time) / 60.0

    # --- Individual Standalone Accuracies ---
    print(f"\n=== 5-Model Ensemble Evaluation Complete ({elapsed_min:.2f} mins) ===")
    for name in ACTIVE_MODELS:
        m_preds = [1 if p >= THRESHOLD else 0 for p in per_model_probs[name]]
        m_acc = accuracy_score(all_labels, m_preds) * 100.0
        print(f"  {name:<20}: {m_acc:.2f}%")

    # --- Soft-Vote Ensemble (All Images) ---
    ens_acc = accuracy_score(all_labels, all_soft_preds) * 100.0
    ens_prec, ens_rec, ens_f1, _ = precision_recall_fscore_support(
        all_labels, all_soft_preds, average="binary", zero_division=0
    )
    cm = confusion_matrix(all_labels, all_soft_preds)

    print(
        f"\nSoft-Vote Ensemble (All {len(all_labels)}): "
        f"{ens_acc:.2f}% | Prec: {ens_prec:.4f} | Rec: {ens_rec:.4f} | F1: {ens_f1:.4f}"
    )

    # --- Decisive vs. REVIEW Breakdown ---
    decisive_count = len(all_decisive_preds)
    review_count = len(all_labels) - decisive_count
    coverage_pct = (decisive_count / len(all_labels)) * 100.0
    review_pct = (review_count / len(all_labels)) * 100.0
    decisive_acc = (
        accuracy_score(all_decisive_labels, all_decisive_preds) * 100.0
        if decisive_count > 0
        else 0.0
    )

    print(
        f"Decisive Calls (No REVIEW)   : {decisive_acc:.2f}% on "
        f"{decisive_count}/{len(all_labels)} ({coverage_pct:.2f}% coverage)"
    )
    print(f"Routed to REVIEW             : {review_count}/{len(all_labels)} ({review_pct:.2f}%)")

    print("\nSoft-Vote Confusion Matrix (rows=actual [0=fake, 1=real], cols=pred [0=fake, 1=real]):")
    print(cm)

    with open(OUT_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_to_save[0].keys()))
        writer.writeheader()
        writer.writerows(rows_to_save)

    print(f"\nDetailed predictions saved to {OUT_CSV}")


if __name__ == "__main__":
    main()