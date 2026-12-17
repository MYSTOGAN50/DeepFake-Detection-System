import os
import time
import csv
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import torch_directml
from sklearn.metrics import precision_recall_fscore_support
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS
# ==========================================
DATA_DIR = r"H:\Project_D\deepfakefusion_v2_sixsource_dataset"

BATCH_SIZE = 32          # Safe for 8GB VRAM (RX 6600)
EPOCHS = 5               # Reduced to 5 epochs to offset larger model training time
LEARNING_RATE = 1e-4     # Standard fine-tuning learning rate
IMAGE_SIZE = 224         # MobileNetV3 standard input size
NUM_WORKERS = 0          # Safe single-threaded loading for Windows / DirectML

# Initialize AMD GPU via DirectML
DEVICE = torch_directml.device(0)
print(f"Using Device: {DEVICE}")

# ==========================================
# 2. DATA AUGMENTATION & LOADERS
# ==========================================
train_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0))], p=0.3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_test_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load datasets using torchvision's ImageFolder
train_dataset = datasets.ImageFolder(root=os.path.join(DATA_DIR, 'train'), transform=train_transforms)
val_dataset = datasets.ImageFolder(root=os.path.join(DATA_DIR, 'val'), transform=val_test_transforms)
test_dataset = datasets.ImageFolder(root=os.path.join(DATA_DIR, 'test'), transform=val_test_transforms)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=False)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=False)

print("Dataset Loaded Successfully!")
print(f"Classes: {train_dataset.class_to_idx}")
print(f"Training Batches: {len(train_loader)}")

# ==========================================
# 3. MODEL SETUP (MobileNetV3-Large)
# ==========================================
# Load MobileNetV3-Large with pretrained ImageNet weights
model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)

# Modify classifier head for binary classification
in_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_features, 1)

model = model.to(DEVICE)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# ==========================================
# 4. INITIALIZE LOGGING FILES
# ==========================================
csv_filename = "training_log.csv"
json_filename = "training_log.json"

# Initialize CSV log file with headers
with open(csv_filename, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow([
        'Epoch', 'Train_Time_Sec', 'Val_Time_Sec', 'Total_Epoch_Time_Sec', 
        'Train_Loss', 'Train_Acc', 'Val_Loss', 'Val_Acc', 'Precision', 'Recall', 'F1_Score'
    ])

# Initialize structured JSON container including initial weights metadata
training_history = {
    "project_info": {
        "model_architecture": "MobileNetV3-Large",
        "initial_weights": "ImageNet Pretrained (MobileNet_V3_Large_Weights.DEFAULT)",
        "dataset_path": DATA_DIR
    },
    "hyperparameters": {
        "batch_size": BATCH_SIZE,
        "total_epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "image_size": IMAGE_SIZE
    },
    "history": []
}

# ==========================================
# 5. TRAINING & VALIDATION LOOPS
# ==========================================
best_val_acc = 0.0

for epoch in range(EPOCHS):
    # ------------------------------------------
    # TRAINING PHASE
    # ------------------------------------------
    train_start_time = time.time()
    
    model.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0
    
    progress_bar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}] Training")
    
    for images, labels in progress_bar:
        images = images.to(DEVICE)
        labels = labels.float().unsqueeze(1).to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        
        preds = (torch.sigmoid(outputs) > 0.5).float()
        correct_train += (preds == labels).sum().item()
        total_train += labels.size(0)

        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    scheduler.step()
    
    train_duration = time.time() - train_start_time
    epoch_loss = running_loss / total_train
    epoch_acc = correct_train / total_train

    # ------------------------------------------
    # VALIDATION PHASE
    # ------------------------------------------
    val_start_time = time.time()
    
    model.eval()
    val_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.float().unsqueeze(1).to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_duration = time.time() - val_start_time
    val_epoch_loss = val_loss / len(val_dataset)
    
    # Calculate Metrics
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='binary', zero_division=0)
    val_epoch_acc = sum(1 for p, l in zip(all_preds, all_labels) if p == l) / len(all_labels)

    total_epoch_time = train_duration + val_duration

    # Print Detailed Summary
    print(f"⏱️  Timings -> Train: {train_duration:.2f}s | Val: {val_duration:.2f}s | Total: {total_epoch_time:.2f}s ({total_epoch_time/60:.2f} mins)")
    print(f"   Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc*100:.2f}%")
    print(f"   Val Loss:   {val_epoch_loss:.4f} | Val Acc:   {val_epoch_acc*100:.2f}%")
    print(f"   Val Metrics -> Precision: {precision:.4f} | Recall: {recall:.4f} | F1-Score: {f1:.4f}")

    # ------------------------------------------
    # LOGGING RESULTS (CSV & JSON)
    # ------------------------------------------
    # Append to CSV
    with open(csv_filename, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            epoch + 1, 
            round(train_duration, 2), 
            round(val_duration, 2), 
            round(total_epoch_time, 2),
            round(epoch_loss, 4), 
            round(epoch_acc, 4), 
            round(val_epoch_loss, 4), 
            round(val_epoch_acc, 4), 
            round(precision, 4), 
            round(recall, 4), 
            round(f1, 4)
        ])

    # Append to JSON structure and save
    epoch_dict = {
        "epoch": epoch + 1,
        "timings": {
            "train_time_sec": round(train_duration, 2),
            "val_time_sec": round(val_duration, 2),
            "total_epoch_time_sec": round(total_epoch_time, 2)
        },
        "performance": {
            "train_loss": round(epoch_loss, 4),
            "train_acc": round(epoch_acc, 4),
            "val_loss": round(val_epoch_loss, 4),
            "val_acc": round(val_epoch_acc, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4)
        }
    }
    training_history["history"].append(epoch_dict)
    
    with open(json_filename, 'w') as jf:
        json.dump(training_history, jf, indent=4)

    # Save best model checkpoint
    if val_epoch_acc > best_val_acc:
        best_val_acc = val_epoch_acc
        torch.save(model.state_dict(), "best_mobilenetv3_large_deepfake.pth")
        print(f"   --> Saved New Best Model Checkpoint (Val Acc: {val_epoch_acc*100:.2f}%)\n")

print(f"\nTraining Complete! Best Validation Accuracy: {best_val_acc * 100:.2f}%")
print(f"📁 Logs successfully saved to {csv_filename} and {json_filename}")