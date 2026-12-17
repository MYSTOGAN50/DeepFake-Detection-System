import os
import csv
import json
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import torch_directml
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATA_DIR = r"H:\Project_D\deepfakefusion_v2_sixsource_dataset"
BATCH_SIZE = 16
IMAGE_SIZE = 224
NUM_WORKERS = 2
EPOCHS = 5
LR = 1e-4
THRESHOLD = 0.50

CHECKPOINT_PATH = "best_densenet121_deepfake.pth"
LOG_CSV = "densenet121_training_log.csv"
LOG_JSON = "densenet121_training_log.json"
TEST_METRICS_JSON = "densenet121_metrics.json"


def map_targets_real_is_one(target):
    # ImageFolder alphabetical order: 'fake' -> 0, 'real' -> 1
    return int(target)


def main():
    device = torch_directml.device(0)
    print(f"Using Device: {device}")

    train_transforms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    eval_transforms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(
        root=os.path.join(DATA_DIR, "train"),
        transform=train_transforms,
        target_transform=map_targets_real_is_one,
    )
    val_dataset = datasets.ImageFolder(
        root=os.path.join(DATA_DIR, "val"),
        transform=eval_transforms,
        target_transform=map_targets_real_is_one,
    )
    test_dataset = datasets.ImageFolder(
        root=os.path.join(DATA_DIR, "test"),
        transform=eval_transforms,
        target_transform=map_targets_real_is_one,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=False
    )

    print("Dataset Loaded Successfully!")
    print(f"Classes: {train_dataset.class_to_idx}")
    print(
        f"Training Batches: {len(train_loader)} | "
        f"Val Batches: {len(val_loader)} | Test Batches: {len(test_loader)}"
    )

    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    model.classifier = nn.Linear(model.classifier.in_features, 1)
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best_val_acc = 0.0
    history = []
    run_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch [{epoch}/{EPOCHS}] Starting...")

        # --- Train ---
        model.train()
        train_start = time.time()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in tqdm(train_loader, desc=f"Epoch [{epoch}/{EPOCHS}] Training"):
            images = images.to(device)
            targets = labels.float().unsqueeze(1).to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            batch_size_now = labels.size(0)
            train_loss_sum += loss.item() * batch_size_now

            probs = torch.sigmoid(outputs).squeeze(1).detach().cpu()
            preds = (probs >= THRESHOLD).long()
            train_correct += (preds == labels).sum().item()
            train_total += batch_size_now

        train_time = time.time() - train_start
        train_loss = train_loss_sum / train_total
        train_acc = (train_correct / train_total) * 100.0

        # --- Validate ---
        model.eval()
        val_start = time.time()
        val_loss_sum = 0.0
        val_preds = []
        val_labels = []

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch [{epoch}/{EPOCHS}] Validating"):
                images = images.to(device)
                targets = labels.float().unsqueeze(1).to(device)

                outputs = model(images)
                loss = criterion(outputs, targets)

                val_loss_sum += loss.item() * labels.size(0)
                probs = torch.sigmoid(outputs).squeeze(1).cpu()
                preds = (probs >= THRESHOLD).int().tolist()

                val_preds.extend(preds)
                val_labels.extend(labels.tolist())

        val_time = time.time() - val_start
        total_epoch_time = train_time + val_time
        val_loss = val_loss_sum / len(val_labels)
        val_acc = accuracy_score(val_labels, val_preds) * 100.0
        val_prec, val_rec, val_f1, _ = precision_recall_fscore_support(
            val_labels, val_preds, average="binary", zero_division=0
        )

        saved_best = False
        if (val_acc / 100.0) > best_val_acc:
            best_val_acc = val_acc / 100.0
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            saved_best = True

        print(
            f"Timings -> Train: {train_time:.2f}s | Val: {val_time:.2f}s | "
            f"Total: {total_epoch_time:.2f}s ({total_epoch_time / 60.0:.2f} mins)"
        )
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"   Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        print(
            f"   Val Metrics -> Precision: {val_prec:.4f} | "
            f"Recall: {val_rec:.4f} | F1-Score: {val_f1:.4f}"
        )
        if saved_best:
            print(f"   --> Saved New Best Model Checkpoint (Val Acc: {val_acc:.2f}%)")

        history.append({
            "epoch": epoch,
            "train_time_sec": round(train_time, 2),
            "val_time_sec": round(val_time, 2),
            "total_time_sec": round(total_epoch_time, 2),
            "train_loss": round(train_loss, 4),
            "train_acc_pct": round(train_acc, 2),
            "val_loss": round(val_loss, 4),
            "val_acc_pct": round(val_acc, 2),
            "val_precision": round(val_prec, 4),
            "val_recall": round(val_rec, 4),
            "val_f1": round(val_f1, 4),
            "saved_best": saved_best,
        })

    print(f"\nTraining Complete! Best Validation Accuracy: {best_val_acc * 100.0:.2f}%")

    with open(LOG_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    with open(LOG_JSON, mode="w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Logs successfully saved to {LOG_CSV} and {LOG_JSON}")

    # ==========================================
    # 5. TEST SET EVALUATION (BEST CHECKPOINT)
    # ==========================================
    print("\n=== Test Set Evaluation (Best Checkpoint) ===")
    eval_model = models.densenet121(weights=None)
    eval_model.classifier = nn.Linear(eval_model.classifier.in_features, 1)
    eval_model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False))
    eval_model = eval_model.to(device).eval()

    test_start = time.time()
    test_loss_sum = 0.0
    test_preds = []
    test_labels = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating DenseNet-121 Test Set"):
            images = images.to(device)
            targets = labels.float().unsqueeze(1).to(device)

            outputs = eval_model(images)
            loss = criterion(outputs, targets)

            test_loss_sum += loss.item() * labels.size(0)
            probs = torch.sigmoid(outputs).squeeze(1).cpu()
            preds = (probs >= THRESHOLD).int().tolist()

            test_preds.extend(preds)
            test_labels.extend(labels.tolist())

    test_time = time.time() - test_start
    total_run_mins = (time.time() - run_start) / 60.0
    test_loss = test_loss_sum / len(test_labels)
    test_acc = accuracy_score(test_labels, test_preds) * 100.0
    test_prec, test_rec, test_f1, _ = precision_recall_fscore_support(
        test_labels, test_preds, average="binary", zero_division=0
    )
    cm = confusion_matrix(test_labels, test_preds)
    report_txt = classification_report(
        test_labels, test_preds, target_names=["fake (0)", "real (1)"], digits=4, zero_division=0
    )

    print(f"Test Time: {test_time:.2f}s | Total Run Time: {total_run_mins:.2f} mins")
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
    print(f"Test Metrics -> Precision: {test_prec:.4f} | Recall: {test_rec:.4f} | F1-Score: {test_f1:.4f}")
    print("\nConfusion Matrix (rows=actual [0=fake, 1=real], cols=pred [0=fake, 1=real]):")
    print(cm)
    print("\nClassification Report:")
    print(report_txt)

    test_summary = {
        "model": "densenet121",
        "checkpoint": CHECKPOINT_PATH,
        "test_time_sec": round(test_time, 2),
        "total_run_min": round(total_run_mins, 2),
        "test_loss": round(test_loss, 4),
        "test_acc_pct": round(test_acc, 2),
        "precision": round(test_prec, 4),
        "recall": round(test_rec, 4),
        "f1_score": round(test_f1, 4),
        "confusion_matrix": cm.tolist(),
    }
    with open(TEST_METRICS_JSON, mode="w", encoding="utf-8") as f:
        json.dump(test_summary, f, indent=2)

    print(f"Test metrics saved to {TEST_METRICS_JSON}")


if __name__ == "__main__":
    main()