import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import torch_directml
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATA_DIR = r"H:\Project_D\deepfakefusion_v2_sixsource_dataset"
V3_CHECKPOINT = "best_mobilenetv3_large_deepfake.pth"
RESNET_CHECKPOINT = "best_resnet50_deepfake.pth"

BATCH_SIZE = 32
IMAGE_SIZE = 224
NUM_WORKERS = 0
THRESHOLD = 0.50       # >= 0.50 -> real (1), < 0.50 -> fake (0)
REVIEW_LOW = 0.35      # Borderline review band on P(fake)
REVIEW_HIGH = 0.65

DEVICE = torch_directml.device(0)
print(f"Using Device: {DEVICE}")

# ==========================================
# 2. TEST DATASET & LOADER
# ==========================================
test_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

test_dataset = datasets.ImageFolder(root=os.path.join(DATA_DIR, "test"), transform=test_transforms)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=False)

print(f"Test Images Found: {len(test_dataset)} | Class Mapping: {test_dataset.class_to_idx}")

# ==========================================
# 3. LOAD BOTH MODELS
# ==========================================
v3_model = models.mobilenet_v3_large(weights=None)
v3_model.classifier[3] = nn.Linear(v3_model.classifier[3].in_features, 1)
v3_model.load_state_dict(torch.load(V3_CHECKPOINT, map_location="cpu", weights_only=False))
v3_model = v3_model.to(DEVICE).eval()

resnet_model = models.resnet50(weights=None)
resnet_model.fc = nn.Linear(resnet_model.fc.in_features, 1)
resnet_model.load_state_dict(torch.load(RESNET_CHECKPOINT, map_location="cpu", weights_only=False))
resnet_model = resnet_model.to(DEVICE).eval()

# ==========================================
# 4. RUN ENSEMBLE EVALUATION ON TEST SET
# ==========================================
start_time = time.time()
all_labels = []
v3_preds, res_preds, soft_preds = [], [], []
decisive_labels, decisive_preds = [], []

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Evaluating V3 + ResNet-50 Ensemble"):
        images = images.to(DEVICE)

        p_real_v3 = torch.sigmoid(v3_model(images)).squeeze(1).cpu()
        p_real_res = torch.sigmoid(resnet_model(images)).squeeze(1).cpu()

        avg_p_real = (p_real_v3 + p_real_res) / 2.0
        avg_p_fake = 1.0 - avg_p_real

        pred_v3 = (p_real_v3 >= THRESHOLD).int()
        pred_res = (p_real_res >= THRESHOLD).int()
        pred_soft = (avg_p_real >= THRESHOLD).int()

        agreed = (pred_v3 == pred_res)
        in_band = (avg_p_fake >= REVIEW_LOW) & (avg_p_fake <= REVIEW_HIGH)
        is_decisive = agreed & (~in_band)

        all_labels.extend(labels.tolist())
        v3_preds.extend(pred_v3.tolist())
        res_preds.extend(pred_res.tolist())
        soft_preds.extend(pred_soft.tolist())

        decisive_labels.extend(labels[is_decisive].tolist())
        decisive_preds.extend(pred_soft[is_decisive].tolist())

elapsed = time.time() - start_time
total_n = len(all_labels)
decisive_n = len(decisive_labels)
review_n = total_n - decisive_n

soft_acc = accuracy_score(all_labels, soft_preds)
prec, rec, f1, _ = precision_recall_fscore_support(all_labels, soft_preds, average="binary", zero_division=0)
cm = confusion_matrix(all_labels, soft_preds)
decisive_acc = accuracy_score(decisive_labels, decisive_preds) if decisive_n > 0 else 0.0

print(f"\n=== V3 + ResNet-50 Ensemble Test Evaluation ({elapsed/60:.2f} mins) ===")
print(f"MobileNetV3-Large Alone : {accuracy_score(all_labels, v3_preds)*100:.2f}%")
print(f"ResNet-50 Alone         : {accuracy_score(all_labels, res_preds)*100:.2f}%")
print(f"Soft-Vote Ensemble (All): {soft_acc*100:.2f}% | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")
print(f"Decisive Calls (No REVIEW): {decisive_acc*100:.2f}% on {decisive_n}/{total_n} images ({decisive_n/total_n*100:.2f}% coverage)")
print(f"Routed to REVIEW        : {review_n}/{total_n} images ({review_n/total_n*100:.2f}%)")
print("\nSoft-Vote Confusion Matrix (rows=actual [0=fake, 1=real], cols=pred [0=fake, 1=real]):")
print(cm)