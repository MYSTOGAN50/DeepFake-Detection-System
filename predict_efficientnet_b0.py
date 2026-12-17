import os
import csv
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image, UnidentifiedImageError
import torch_directml
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================
CHECKPOINT_PATH = "best_efficientnet_b0_deepfake.pth"
INPUT_FOLDER = r"H:\XAMPP\htdocs\Proj\Gpt\try\New folder"
IMAGE_PATHS = []        # Used only if INPUT_FOLDER is None or empty
RECURSIVE = False

BATCH_SIZE = 32
IMAGE_SIZE = 224
THRESHOLD = 0.50        # >= THRESHOLD -> 'real', < THRESHOLD -> 'fake'
OUTPUT_CSV = "efficientnet_b0_unseen_predictions.csv"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
DEVICE = torch_directml.device(0)


# ==========================================
# 2. COLLECT IMAGES
# ==========================================
def collect_images(image_paths, input_folder, recursive=False):
    paths = []
    if input_folder:
        if not os.path.isdir(input_folder):
            raise FileNotFoundError(f"Folder not found: {input_folder}")
        if recursive:
            for root, _, files in os.walk(input_folder):
                for fname in sorted(files):
                    if fname.lower().endswith(IMAGE_EXTENSIONS):
                        paths.append(os.path.join(root, fname))
        else:
            for fname in sorted(os.listdir(input_folder)):
                full_path = os.path.join(input_folder, fname)
                if os.path.isfile(full_path) and fname.lower().endswith(IMAGE_EXTENSIONS):
                    paths.append(full_path)
    else:
        for p in image_paths:
            if os.path.isfile(p):
                paths.append(p)
            else:
                print(f"⚠️ Skipping missing file: {p}")
    return paths


# ==========================================
# 3. LOAD MODEL
# ==========================================
infer_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

model = models.efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False))
model = model.to(DEVICE).eval()


# ==========================================
# 4. RUN INFERENCE
# ==========================================
target_paths = collect_images(IMAGE_PATHS, INPUT_FOLDER, recursive=RECURSIVE)
if not target_paths:
    print("No valid images found.")
    raise SystemExit

valid_paths = []
tensors = []
for p in target_paths:
    try:
        with Image.open(p) as img:
            tensors.append(infer_transform(img.convert("RGB")))
            valid_paths.append(p)
    except (UnidentifiedImageError, OSError) as e:
        print(f"⚠️ Could not read '{p}': {e}")

rows = []
with torch.no_grad():
    for i in tqdm(range(0, len(tensors), BATCH_SIZE), desc="EfficientNet-B0 Unseen"):
        batch = torch.stack(tensors[i:i + BATCH_SIZE]).to(DEVICE)
        batch_paths = valid_paths[i:i + BATCH_SIZE]

        probs_real = torch.sigmoid(model(batch)).squeeze(1).cpu().tolist()
        if isinstance(probs_real, float):
            probs_real = [probs_real]

        for path, p_real in zip(batch_paths, probs_real):
            p_fake = 1.0 - p_real
            pred = "real" if p_real >= THRESHOLD else "fake"
            conf_pct = round((p_real if pred == "real" else p_fake) * 100.0, 2)

            rows.append({
                "image_path": path,
                "prediction": pred,
                "confidence_pct": conf_pct,
                "prob_real": round(p_real, 4),
                "prob_fake": round(p_fake, 4),
            })

print("\n=== EfficientNet-B0 Unseen Predictions ===")
for r in rows:
    fname = os.path.basename(r["image_path"])
    print(
        f"{fname:48s} | pred={r['prediction']:4s} | "
        f"conf={r['confidence_pct']:6.2f}% | P(real)={r['prob_real']:.4f} | P(fake)={r['prob_fake']:.4f}"
    )

with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["image_path", "prediction", "confidence_pct", "prob_real", "prob_fake"])
    writer.writeheader()
    writer.writerows(rows)

print(f"\n📁 Predictions saved to {OUTPUT_CSV}")