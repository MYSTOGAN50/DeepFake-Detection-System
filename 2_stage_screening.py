import os
import csv
import cv2
import numpy as np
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

INPUT_FOLDER = r"H:\XAMPP\htdocs\Proj\Gpt\try\New folder"
IMAGE_PATHS = []        # Used only if INPUT_FOLDER is None or empty
RECURSIVE = False

BATCH_SIZE = 32
IMAGE_SIZE = 224
THRESHOLD = 0.50        # >= THRESHOLD -> 'real', < THRESHOLD -> 'fake'
REVIEW_LOW = 0.35       # Stage 1 borderline review band lower bound (on P(fake))
REVIEW_HIGH = 0.65      # Stage 1 borderline review band upper bound (on P(fake))
CROP_PROMOTE_MAX = 0.25 # Stage 2 max AvgFake to promote a REVIEW image to REAL
PADDING_RATIO = 0.25    # 25% padding around detected face box
MIN_FACE_SIZE = 80      # Ignore tiny spurious face detections (< 80x80 px)

SAVE_CROPS_DIR = None   # Optional: set to a folder path to inspect Stage 2 crops
OUTPUT_CSV = "two_stage_screening_report.csv"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
DEVICE = torch_directml.device(0)


# ==========================================
# 2. IMAGE COLLECTION & FACE CROPPING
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


face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def extract_face_crop(pil_img, padding_ratio=0.25, min_face_size=80):
    """Returns (cropped_pil_image, crop_mode_str)."""
    rgb = np.array(pil_img)
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_face_size, min_face_size),
    )

    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda box: box[2] * box[3])
        pad_x = int(fw * padding_ratio)
        pad_y = int(fh * padding_ratio)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + fw + pad_x)
        y2 = min(h, y + fh + pad_y)

        crop_rgb = rgb[y1:y2, x1:x2]
        return Image.fromarray(crop_rgb), f"FaceBox({fw}x{fh})"

    # Fallback center square crop if no face meets min_face_size
    side = min(h, w)
    cx, cy = w // 2, h // 2
    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    crop_rgb = rgb[y1:y1 + side, x1:x1 + side]
    return Image.fromarray(crop_rgb), "CenterFallback"


# ==========================================
# 3. LOAD MODELS & DUAL-MODEL SCORER
# ==========================================
infer_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

v3_model = models.mobilenet_v3_large(weights=None)
v3_model.classifier[3] = nn.Linear(v3_model.classifier[3].in_features, 1)
v3_model.load_state_dict(torch.load(V3_CHECKPOINT, map_location="cpu", weights_only=False))
v3_model = v3_model.to(DEVICE).eval()

resnet_model = models.resnet50(weights=None)
resnet_model.fc = nn.Linear(resnet_model.fc.in_features, 1)
resnet_model.load_state_dict(torch.load(RESNET_CHECKPOINT, map_location="cpu", weights_only=False))
resnet_model = resnet_model.to(DEVICE).eval()


def score_pil_images(pil_images, desc="Inference"):
    results = []
    tensors = [infer_transform(img) for img in pil_images]

    with torch.no_grad():
        for i in tqdm(range(0, len(tensors), BATCH_SIZE), desc=desc):
            batch = torch.stack(tensors[i:i + BATCH_SIZE]).to(DEVICE)
            v3_real = torch.sigmoid(v3_model(batch)).squeeze(1).cpu().tolist()
            res_real = torch.sigmoid(resnet_model(batch)).squeeze(1).cpu().tolist()

            if isinstance(v3_real, float):
                v3_real = [v3_real]
            if isinstance(res_real, float):
                res_real = [res_real]

            for p_real_v3, p_real_res in zip(v3_real, res_real):
                p_fake_v3 = 1.0 - p_real_v3
                p_fake_res = 1.0 - p_real_res
                pred_v3 = "real" if p_real_v3 >= THRESHOLD else "fake"
                pred_res = "real" if p_real_res >= THRESHOLD else "fake"
                avg_fake = (p_fake_v3 + p_fake_res) / 2.0
                agreed = (pred_v3 == pred_res)

                results.append({
                    "v3_pred": pred_v3,
                    "v3_prob_fake": round(p_fake_v3, 4),
                    "resnet_pred": pred_res,
                    "resnet_prob_fake": round(p_fake_res, 4),
                    "avg_prob_fake": round(avg_fake, 4),
                    "agreed": agreed,
                })
    return results


# ==========================================
# 4. TWO-STAGE EXECUTION
# ==========================================
target_paths = collect_images(IMAGE_PATHS, INPUT_FOLDER, recursive=RECURSIVE)
if not target_paths:
    print("No valid images found.")
    raise SystemExit

valid_paths = []
orig_images = []
for p in target_paths:
    try:
        with Image.open(p) as img:
            orig_images.append(img.convert("RGB"))
            valid_paths.append(p)
    except (UnidentifiedImageError, OSError) as e:
        print(f"⚠️ Could not read '{p}': {e}")

# --- Stage 1: Original Images ---
stage1_scores = score_pil_images(orig_images, desc="Stage 1 (Original)")

review_indices = []
records = []

for idx, (path, s1) in enumerate(zip(valid_paths, stage1_scores)):
    in_uncertain = (REVIEW_LOW <= s1["avg_prob_fake"] <= REVIEW_HIGH)
    needs_stage2 = (not s1["agreed"]) or in_uncertain

    rec = {
        "image_path": path,
        "s1_v3_pred": s1["v3_pred"],
        "s1_v3_fake": s1["v3_prob_fake"],
        "s1_res_pred": s1["resnet_pred"],
        "s1_res_fake": s1["resnet_prob_fake"],
        "s1_avg_fake": s1["avg_prob_fake"],
        "stage2_ran": needs_stage2,
        "crop_mode": "",
        "s2_v3_fake": "",
        "s2_res_fake": "",
        "s2_avg_fake": "",
        "final_decision": s1["v3_pred"].upper() if not needs_stage2 else "REVIEW",
        "decision_reason": "stage1_unanimous_confident" if not needs_stage2 else "",
    }
    records.append(rec)
    if needs_stage2:
        review_indices.append(idx)

# --- Stage 2: Automatic Face-Crop Check on REVIEW Cases ---
if review_indices:
    if SAVE_CROPS_DIR:
        os.makedirs(SAVE_CROPS_DIR, exist_ok=True)

    cropped_pils = []
    crop_modes = []
    for idx in review_indices:
        crop_img, mode = extract_face_crop(
            orig_images[idx],
            padding_ratio=PADDING_RATIO,
            min_face_size=MIN_FACE_SIZE,
        )
        cropped_pils.append(crop_img)
        crop_modes.append(mode)

        if SAVE_CROPS_DIR:
            crop_img.save(os.path.join(SAVE_CROPS_DIR, os.path.basename(valid_paths[idx])))

    stage2_scores = score_pil_images(cropped_pils, desc="Stage 2 (Face-Cropped)")

    for idx, mode, s2 in zip(review_indices, crop_modes, stage2_scores):
        rec = records[idx]
        rec["crop_mode"] = mode
        rec["s2_v3_fake"] = s2["v3_prob_fake"]
        rec["s2_res_fake"] = s2["resnet_prob_fake"]
        rec["s2_avg_fake"] = s2["avg_prob_fake"]

        # Only promote to REAL if a real face box was found, both models agree REAL,
        # and the cropped AvgFake is well below CROP_PROMOTE_MAX (0.25).
        both_cropped_real = (s2["v3_pred"] == "real" and s2["resnet_pred"] == "real")
        high_conf_real = (s2["avg_prob_fake"] < CROP_PROMOTE_MAX)

        if mode != "CenterFallback" and both_cropped_real and high_conf_real:
            rec["final_decision"] = "REAL"
            rec["decision_reason"] = f"stage2_crop_cleared ({mode})"
        else:
            rec["final_decision"] = "REVIEW"
            rec["decision_reason"] = f"stage2_retained_review ({mode}, s2_avg={s2['avg_prob_fake']:.2f})"

# ==========================================
# 5. SUMMARY & CSV EXPORT
# ==========================================
print("\n=== Two-Stage Deepfake Screening Summary ===")
for r in records:
    fname = os.path.basename(r["image_path"])
    s1_info = f"S1[V3={r['s1_v3_fake']:.2f}, Res={r['s1_res_fake']:.2f}]"
    if r["stage2_ran"]:
        s2_info = f" -> S2[V3={r['s2_v3_fake']:.2f}, Res={r['s2_res_fake']:.2f}, {r['crop_mode']}]"
    else:
        s2_info = ""
    print(f"[{r['final_decision']:6s}] {fname:48s} | {s1_info}{s2_info} | {r['decision_reason']}")

if OUTPUT_CSV and records:
    with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"\n📁 Full report saved to {OUTPUT_CSV}")