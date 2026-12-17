import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import torch_directml

# ==========================================
# CONFIGURATION
# ==========================================
DATA_DIR = r"H:\Project_D\deepfakefusion_v2_sixsource_dataset"
BATCH_SIZE = 8  # Small batch size for quick verification
IMAGE_SIZE = 224

# Setup Device
DEVICE = torch_directml.device(0)
print(f"-> Testing Device: {DEVICE}")

# ==========================================
# DATASET & LOADER CHECK
# ==========================================
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

print("-> Loading tiny subset of train & val folders...")
train_dataset = datasets.ImageFolder(root=os.path.join(DATA_DIR, 'train'), transform=transform)
val_dataset = datasets.ImageFolder(root=os.path.join(DATA_DIR, 'val'), transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Success! Found classes: {train_dataset.class_to_idx}")

# ==========================================
# MODEL FORWARD-PASS CHECK
# ==========================================
print("-> Initializing MobileNetV3-Small for smoke test...")
model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
in_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_features, 1)
model = model.to(DEVICE)
model.eval()

criterion = nn.BCEWithLogitsLoss()

print("-> Running test forward pass on 1 single batch...")
images, labels = next(iter(train_loader))
images = images.to(DEVICE)
labels = labels.float().unsqueeze(1).to(DEVICE)

with torch.no_grad():
    outputs = model(images)
    loss = criterion(outputs, labels)

print(f"-> Output Tensor Shape: {outputs.shape}")
print(f"-> Forward Pass Successful! Smoke Test Loss: {loss.item():.4f}")
print("\n✅ Everything is in order! Your dataset paths, data loaders, model modification, and RX 6600 DirectML setup are working correctly.")