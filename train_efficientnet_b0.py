import os
import time
import json
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import precision_recall_fscore_support, classification_report, confusion_matrix
import torch_directml
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATA_DIR = r"H:\Project_D\deepfakefusion_v2_sixsource_dataset"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
TEST_DIR = os.path.join(DATA_DIR, "test")

IMAGE_SIZE = 224
BATCH_SIZE = 16          # Safe default for 8 GB VRAM on DirectML
EPOCHS = 5
LR = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0          # Keep 0 on Windows + DirectML to avoid spawn issues

BEST_WEIGHTS_PATH = "best_efficientnet_b0_deepfake.pth"
HISTORY_CSV_PATH = "efficientnet_b0_training_log.csv"
HISTORY_JSON_PATH = "efficientnet_b0_training_log.json"
METRICS_JSON_PATH = "efficientnet_b0_metrics.json"

DEVICE = torch_directml.device(0)


# ==========================================
# 2. DATA TRANSFORMS & LOADERS
# ==========================================
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
val_dataset = datasets.ImageFolder(VAL_DIR, transform=eval_transform)
test_dataset = datasets.ImageFolder(TEST_DIR, transform=eval_transform)

# Map target class to 1.0 for 'real' and 0.0 for 'fake' to match your existing convention
real_idx = train_dataset.class_to_idx["real"]


def map_targets_real_is_one(targets):
    return torch.tensor([1.0 if t == real_idx else 0.0 for t in targets], dtype=torch.float32)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=False,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False,
)


# ==========================================
# 3. MODEL SETUP
# ==========================================
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, 1)
model = model.to(DEVICE)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)


# ==========================================
# 4. TRAIN & EVALUATE HELPERS
# ==========================================
def run_epoch(loader, epoch_idx, total_epochs, training=True):
    model.train() if training else model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    ctx = torch.enable_grad() if training else torch.no_grad()
    desc = f"Epoch [{epoch_idx}/{total_epochs}] Training" if training else f"Epoch [{epoch_idx}/{total_epochs}] Eval"

    start_sec = time.time()
    with ctx:
        pbar = tqdm(loader, desc=desc, leave=False)
        for images, raw_labels in pbar:
            images = images.to(DEVICE)
            targets = map_targets_real_is_one(raw_labels).to(DEVICE).unsqueeze(1)

            if training:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, targets)

            if training:
                loss.backward()
                optimizer.step()

            probs_real = torch.sigmoid(logits).squeeze(1)
            preds = (probs_real >= 0.5).float()
            y_true = targets.squeeze(1)

            total_loss += loss.item() * images.size(0)
            correct += (preds == y_true).sum().item()
            total += images.size(0)

            if not training:
                all_preds.extend(preds.cpu().numpy().astype(int).tolist())
                all_targets.extend(y_true.cpu().numpy().astype(int).tolist())
            else:
                pbar.set_postfix(loss=f"{loss.item():.4f}")

    elapsed_sec = time.time() - start_sec
    avg_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)

    if not training:
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_targets, all_preds, average="binary", zero_division=0
        )
        return avg_loss, accuracy, precision, recall, f1, elapsed_sec, all_targets, all_preds

    return avg_loss, accuracy, elapsed_sec


# ==========================================
# 5. TRAINING LOOP
# ==========================================
best_val_acc = 0.0
csv_rows = []
json_history = []
run_start = time.time()

print(f"Using Device: {DEVICE}")
print("Dataset Loaded Successfully!")
print(f"Classes: {train_dataset.class_to_idx}")
print(f"Training Batches: {len(train_loader)}\n")

for epoch in range(1, EPOCHS + 1):
    print(f"Epoch [{epoch}/{EPOCHS}] Starting...")

    train_loss, train_acc, train_sec = run_epoch(train_loader, epoch, EPOCHS, training=True)
    val_loss, val_acc, val_prec, val_rec, val_f1, val_sec, _, _ = run_epoch(
        val_loader, epoch, EPOCHS, training=False
    )
    scheduler.step()

    total_epoch_sec = train_sec + val_sec
    total_epoch_min = total_epoch_sec / 60.0

    print(
        f"⏱️  Timings -> Train: {train_sec:.2f}s | Val: {val_sec:.2f}s | "
        f"Total: {total_epoch_sec:.2f}s ({total_epoch_min:.2f} mins)"
    )
    print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
    print(f"   Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc*100:.2f}%")
    print(f"   Val Metrics -> Precision: {val_prec:.4f} | Recall: {val_rec:.4f} | F1-Score: {val_f1:.4f}")

    saved_best = False
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), BEST_WEIGHTS_PATH)
        saved_best = True
        print(f"   --> Saved New Best Model Checkpoint (Val Acc: {best_val_acc*100:.2f}%)")
    print()

    csv_rows.append({
        "Epoch": epoch,
        "Train_Time_Sec": round(train_sec, 2),
        "Val_Time_Sec": round(val_sec, 2),
        "Total_Epoch_Time_Sec": round(total_epoch_sec, 2),
        "Train_Loss": round(train_loss, 4),
        "Train_Acc": round(train_acc, 4),
        "Val_Loss": round(val_loss, 4),
        "Val_Acc": round(val_acc, 4),
        "Precision": round(val_prec, 4),
        "Recall": round(val_rec, 4),
        "F1_Score": round(val_f1, 4),
    })

    json_history.append({
        "epoch": epoch,
        "timings": {
            "train_time_sec": round(train_sec, 2),
            "val_time_sec": round(val_sec, 2),
            "total_epoch_time_sec": round(total_epoch_sec, 2),
        },
        "performance": {
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "precision": round(val_prec, 4),
            "recall": round(val_rec, 4),
            "f1_score": round(val_f1, 4),
        },
        "saved_best": saved_best,
    })

with open(HISTORY_CSV_PATH, mode="w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
    writer.writeheader()
    writer.writerows(csv_rows)

log_bundle = {
    "project_info": {
        "model_architecture": "EfficientNet-B0",
        "initial_weights": "ImageNet Pretrained (EfficientNet_B0_Weights.DEFAULT)",
        "dataset_path": DATA_DIR,
    },
    "hyperparameters": {
        "batch_size": BATCH_SIZE,
        "total_epochs": EPOCHS,
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "image_size": IMAGE_SIZE,
    },
    "best_val_acc": round(best_val_acc, 4),
    "history": json_history,
}

with open(HISTORY_JSON_PATH, "w", encoding="utf-8") as f:
    json.dump(log_bundle, f, indent=2)

print(f"Training Complete! Best Validation Accuracy: {best_val_acc*100:.2f}%")
print(f"📁 Logs successfully saved to {HISTORY_CSV_PATH} and {HISTORY_JSON_PATH}\n")

# ==========================================
# 6. FINAL TEST EVALUATION
# ==========================================
model.load_state_dict(torch.load(BEST_WEIGHTS_PATH, map_location="cpu", weights_only=False))
model = model.to(DEVICE)

test_loss, test_acc, test_prec, test_rec, test_f1, test_sec, y_true_test, y_pred_test = run_epoch(
    test_loader, EPOCHS, EPOCHS, training=False
)
total_run_sec = time.time() - run_start

cm = confusion_matrix(y_true_test, y_pred_test)
report = classification_report(
    y_true_test,
    y_pred_test,
    target_names=["fake (0)", "real (1)"],
    digits=4,
    zero_division=0,
)

print("=== Test Set Evaluation (Best Checkpoint) ===")
print(f"Test Time: {test_sec:.2f}s | Total Run Time: {total_run_sec/60:.2f} mins")
print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc*100:.2f}%")
print(f"Test Metrics -> Precision: {test_prec:.4f} | Recall: {test_rec:.4f} | F1-Score: {test_f1:.4f}")
print("\nConfusion Matrix (rows=actual [0=fake, 1=real], cols=pred [0=fake, 1=real]):")
print(cm)
print("\nClassification Report:")
print(report)

test_summary = {
    "model": "efficientnet_b0",
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "best_val_acc": round(best_val_acc, 4),
    "test_loss": round(test_loss, 4),
    "test_acc": round(test_acc, 4),
    "test_precision": round(test_prec, 4),
    "test_recall": round(test_rec, 4),
    "test_f1": round(test_f1, 4),
    "test_time_sec": round(test_sec, 2),
    "total_run_sec": round(total_run_sec, 2),
    "confusion_matrix": cm.tolist(),
    "checkpoint": BEST_WEIGHTS_PATH,
}

with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
    json.dump(test_summary, f, indent=2)

print(f"📁 Test metrics saved to {METRICS_JSON_PATH}")