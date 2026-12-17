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
V3_CHECKPOINT = "best_mobilenetv3_large_deepfake.pth"
RESNET_CHECKPOINT = "best_resnet50_deepfake.pth"

# Point to your folder (try the original folder first, then change to cropped_faces to compare)
INPUT_FOLDER = r"H:\XAMPP\htdocs\Proj\Gpt\try\New folder"
IMAGE_PATHS = []     # Used only if INPUT_FOLDER is None
RECURSIVE = False

BATCH_SIZE = 32
IMAGE_SIZE = 224
THRESHOLD = 0.50          # >= THRESHOLD -> 'real', < THRESHOLD -> 'fake'
REVIEW_LOW = 0.35         # Borderline review band lower bound (on P(fake))
REVIEW_HIGH = 0.65        # Borderline review band upper bound (on P(fake))
OUTPUT_CSV = "two_model_review.csv"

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
# 3. LOAD BOTH MODELS
# ==========================================
infer_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

v3_model = models.mobilenet_v3_large(weights=None)
v3_model.classifier[3] = nn.Linear(v3_model.classifier[3].in_features, 1)
v3_model.load_state_dict(torch.load(V3_CHECKPOINT, map_location="cpu", weights_only=False))
v3_model = v3_model.to(DEVICE).eval()

resnet_model = models.resnet50(weights=None)
resnet_model.fc = nn.Linear(resnet_model.fc.in_features, 1)
resnet_model.load_state_dict(torch.load(RESNET_CHECKPOINT, map_location="cpu", weights_only=False))
resnet_model = resnet_model.to(DEVICE).eval()


# ==========================================
# 4. RUN DUAL-MODEL INFERENCE & REVIEW LOGIC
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
    for i in tqdm(range(0, len(tensors), BATCH_SIZE), desc="Running Dual-Model Check"):
        batch = torch.stack(tensors[i:i + BATCH_SIZE]).to(DEVICE)
        batch_paths = valid_paths[i:i + BATCH_SIZE]

        v3_real = torch.sigmoid(v3_model(batch)).squeeze(1).cpu().tolist()
        res_real = torch.sigmoid(resnet_model(batch)).squeeze(1).cpu().tolist()

        if isinstance(v3_real, float):
            v3_real = [v3_real]
        if isinstance(res_real, float):
            res_real = [res_real]

        for path, p_real_v3, p_real_res in zip(batch_paths, v3_real, res_real):
            p_fake_v3 = 1.0 - p_real_v3
            p_fake_res = 1.0 - p_real_res

            pred_v3 = "real" if p_real_v3 >= THRESHOLD else "fake"
            pred_res = "real" if p_real_res >= THRESHOLD else "fake"

            avg_prob_fake = (p_fake_v3 + p_fake_res) / 2.0
            agreed = (pred_v3 == pred_res)
            in_uncertain_band = (REVIEW_LOW <= avg_prob_fake <= REVIEW_HIGH)

            if not agreed or in_uncertain_band:
                decision = "REVIEW"
                reason = "disagreement" if not agreed else "uncertain_avg_prob"
            else:
                decision = pred_v3.upper()
                reason = "unanimous_confident"

            rows.append({
                "image_path": path,
                "v3_pred": pred_v3,
                "v3_prob_fake": round(p_fake_v3, 4),
                "resnet_pred": pred_res,
                "resnet_prob_fake": round(p_fake_res, 4),
                "avg_prob_fake": round(avg_prob_fake, 4),
                "agreed": agreed,
                "decision": decision,
                "reason": reason,
            })

print("\n=== Two-Model Agreement & Review Summary ===")
for r in rows:
    fname = os.path.basename(r["image_path"])
    print(
        f"[{r['decision']:6s}] {fname:48s} | "
        f"V3={r['v3_pred']:4s} ({r['v3_prob_fake']:.2f}) | "
        f"ResNet={r['resnet_pred']:4s} ({r['resnet_prob_fake']:.2f}) | "
        f"AvgFake={r['avg_prob_fake']:.2f} ({r['reason']})"
    )

if OUTPUT_CSV and rows:
    with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_path", "v3_pred", "v3_prob_fake",
                "resnet_pred", "resnet_prob_fake", "avg_prob_fake",
                "agreed", "decision", "reason"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n📁 Review report saved to {OUTPUT_CSV}")