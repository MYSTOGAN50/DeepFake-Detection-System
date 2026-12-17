import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import torch_directml
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATA_DIR = r"H:\Project_D\deepfakefusion_v2_sixsource_dataset"
CHECKPOINT_PATH = "best_resnet50_deepfake.pth"
BATCH_SIZE = 32
IMAGE_SIZE = 224
NUM_WORKERS = 0
THRESHOLD = 0.5

DEVICE = torch_directml.device(0)
print(f"Using Device: {DEVICE}")

# ==========================================
# 2. TEST DATASET & LOADER
# ==========================================
test_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_dataset = datasets.ImageFolder(root=os.path.join(DATA_DIR, "test"), transform=test_transforms)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=False)

print(f"Test Images Found: {len(test_dataset)}")
print(f"Class Mapping: {test_dataset.class_to_idx}")

# ==========================================
# 3. LOAD RESNET-50 MODEL & CHECKPOINT
# ==========================================
model = models.resnet50(weights=None)
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, 1)

model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False))
model = model.to(DEVICE)
model.eval()

# ==========================================
# 4. RUN TEST EVALUATION
# ==========================================
start_time = time.time()
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Evaluating ResNet-50 Test Set"):
        images = images.to(DEVICE)
        outputs = model(images)
        probs = torch.sigmoid(outputs).squeeze(1).cpu().numpy()
        preds = (probs >= THRESHOLD).astype(int)

        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

elapsed = time.time() - start_time

test_acc = accuracy_score(all_labels, all_preds)
precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average="binary", zero_division=0)
cm = confusion_matrix(all_labels, all_preds)

print(f"\nResNet-50 Test Evaluation Complete in {elapsed:.2f}s ({elapsed/60:.2f} mins)")
print(f"Test Accuracy : {test_acc * 100:.2f}%")
print(f"Precision     : {precision:.4f}")
print(f"Recall        : {recall:.4f}")
print(f"F1-Score      : {f1:.4f}")
print("\nConfusion Matrix (rows = actual, cols = predicted):")
print(cm)