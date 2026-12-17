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
CHECKPOINT_PATH = "best_mobilenetv3_large_deepfake.pth"

# Option A: List specific image file paths
IMAGE_PATHS = [
    r"H:\path\to\image1.jpg",
    r"H:\path\to\image2.png",
]

# Option B: Point to a folder of images (set to None if using IMAGE_PATHS above)
INPUT_FOLDER = r"H:\XAMPP\htdocs\Proj\Gpt\try\New folder"  # Example: r"H:\Project_D\unseen_samples"
RECURSIVE = False    # Set True to scan subfolders too

BATCH_SIZE = 32
IMAGE_SIZE = 224
THRESHOLD = 0.5
OUTPUT_CSV = "predictions_log.csv"  # Set to None to skip saving CSV

IDX_TO_CLASS = {0: "fake", 1: "real"}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

DEVICE = torch_directml.device(0)


# ==========================================
# 2. COLLECT VALID IMAGE PATHS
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
# 3. PREPROCESSING & MODEL LOADING
# ==========================================
infer_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

model = models.mobilenet_v3_large(weights=None)
in_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_features, 1)

model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False))
model = model.to(DEVICE)
model.eval()


# ==========================================
# 4. BATCH INFERENCE
# ==========================================
target_paths = collect_images(IMAGE_PATHS, INPUT_FOLDER, recursive=RECURSIVE)

if not target_paths:
    print("No valid images found to predict. Check IMAGE_PATHS or INPUT_FOLDER.")
    raise SystemExit

valid_records = []
tensors = []

for path in target_paths:
    try:
        with Image.open(path) as img:
            rgb_img = img.convert("RGB")
            tensors.append(infer_transform(rgb_img))
            valid_records.append(path)
    except (UnidentifiedImageError, OSError) as e:
        print(f"⚠️ Could not read image '{path}': {e}")

results = []

with torch.no_grad():
    for i in tqdm(range(0, len(tensors), BATCH_SIZE), desc="Predicting Images"):
        batch_tensors = torch.stack(tensors[i:i + BATCH_SIZE]).to(DEVICE)
        batch_paths = valid_records[i:i + BATCH_SIZE]

        logits = model(batch_tensors)
        probs_real = torch.sigmoid(logits).squeeze(1).cpu().tolist()

        # Handle single-item batch edge case where .tolist() returns a float
        if isinstance(probs_real, float):
            probs_real = [probs_real]

        for path, prob_real in zip(batch_paths, probs_real):
            prob_fake = 1.0 - prob_real
            pred_idx = 1 if prob_real >= THRESHOLD else 0
            pred_label = IDX_TO_CLASS[pred_idx]
            confidence = prob_real if pred_idx == 1 else prob_fake

            results.append({
                "image_path": path,
                "prediction": pred_label,
                "confidence_pct": round(confidence * 100, 2),
                "prob_real": round(prob_real, 4),
                "prob_fake": round(prob_fake, 4),
            })

# ==========================================
# 5. DISPLAY & SAVE RESULTS
# ==========================================
print("\n=== Prediction Results ===")
for r in results:
    print(
        f"[{r['prediction'].upper():4s}] {r['confidence_pct']:6.2f}% "
        f"(P(real)={r['prob_real']:.4f}, P(fake)={r['prob_fake']:.4f}) -> {r['image_path']}"
    )

if OUTPUT_CSV and results:
    with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "prediction", "confidence_pct", "prob_real", "prob_fake"]
        )
        writer.writeheader()
        writer.writerows(results)
    print(f"\n📁 Results saved to {OUTPUT_CSV}")