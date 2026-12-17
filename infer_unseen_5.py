import os
import csv
import time
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import (
    mobilenet_v3_small,
    mobilenet_v3_large,
    resnet50,
    efficientnet_b0,
    convnext_tiny,
)
import torch_directml
from tqdm import tqdm

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

# ==========================================
# 1. CONFIGURATION
# ==========================================
INPUT_FOLDER = r"H:\XAMPP\htdocs\Proj\Gpt\try\New folder"
IMAGE_PATHS = []

RECURSIVE = False
IMAGE_SIZE = 224
THRESHOLD = 0.50
REVIEW_LOW = 0.35
REVIEW_HIGH = 0.65
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Stage 2: Automatically crop faces on REVIEW images only
ENABLE_STAGE2_FACE_CROP = True
FACE_MARGIN_RATIO = 0.25  # expand detected face box by 25% on each side

ACTIVE_MODELS = [
    "mobilenet_v3_small",
    "mobilenet_v3_large",
    "resnet50",
    "efficientnet_b0",
    "convnext_tiny",
]

CHECKPOINTS = {
    "mobilenet_v3_small": "best_mobilenetv3_small_deepfake.pth",
    "mobilenet_v3_large": "best_mobilenetv3_large_deepfake.pth",
    "resnet50": "best_resnet50_deepfake.pth",
    "efficientnet_b0": "best_efficientnet_b0_deepfake.pth",
    "convnext_tiny": "best_convnext_tiny_deepfake.pth",
}

OUT_CSV = "unseen_5model_predictions.csv"


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
    return checkpoint


def build_model(name, ckpt_path, device):
    if name == "mobilenet_v3_small":
        model = mobilenet_v3_small(weights=None)
        model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, 1)
    elif name == "mobilenet_v3_large":
        model = mobilenet_v3_large(weights=None)
        model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, 1)
    elif name == "resnet50":
        model = resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, 1)
    elif name == "efficientnet_b0":
        model = efficientnet_b0(weights=None)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 1)
    elif name == "convnext_tiny":
        model = convnext_tiny(weights=None)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 1)
    else:
        raise ValueError(f"Unsupported model name: {name}")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = extract_state_dict(checkpoint)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def collect_images(folder, explicit_paths, recursive=False):
    if explicit_paths:
        return [p for p in explicit_paths if os.path.isfile(p)]

    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Input folder not found: {folder}")

    found = []
    if recursive:
        for root, _, files in os.walk(folder):
            for fname in sorted(files):
                if os.path.splitext(fname)[1].lower() in VALID_EXTS:
                    found.append(os.path.join(root, fname))
    else:
        for fname in sorted(os.listdir(folder)):
            fpath = os.path.join(folder, fname)
            if os.path.isfile(fpath) and os.path.splitext(fname)[1].lower() in VALID_EXTS:
                found.append(fpath)
    return found


def load_face_detector():
    if not HAS_CV2:
        return None
    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    if not os.path.exists(cascade_path):
        return None
    detector = cv2.CascadeClassifier(cascade_path)
    return None if detector.empty() else detector


def crop_face_or_center(rgb_img, detector, margin_ratio=0.25):
    w, h = rgb_img.size
    if detector is not None:
        gray = cv2.cvtColor(
            __import__("numpy").array(rgb_img), cv2.COLOR_RGB2GRAY
        )
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if len(faces) > 0:
            # Pick the largest detected face box
            x, y, fw, fh = max(faces, key=lambda box: box[2] * box[3])
            mx = int(fw * margin_ratio)
            my = int(fh * margin_ratio)
            x1 = max(0, x - mx)
            y1 = max(0, y - my)
            x2 = min(w, x + fw + mx)
            y2 = min(h, y + fh + my)
            return rgb_img.crop((x1, y1, x2, y2)), f"FaceBox({x2 - x1}x{y2 - y1})"

    # Fallback: square center crop
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return rgb_img.crop((left, top, left + side, top + side)), f"CenterFallback({side}x{side})"


def run_ensemble_on_pil(rgb_img, models, transform, device):
    tensor_img = transform(rgb_img).unsqueeze(0).to(device)
    probs = {}
    votes = []

    for name in ACTIVE_MODELS:
        logit = models[name](tensor_img)
        p_real = float(torch.sigmoid(logit).squeeze().cpu().item())
        probs[name] = p_real
        votes.append(1 if p_real >= THRESHOLD else 0)

    avg_p_real = sum(probs.values()) / len(probs)
    pred = 1 if avg_p_real >= THRESHOLD else 0
    unanimous = len(set(votes)) == 1
    in_review_band = REVIEW_LOW <= avg_p_real <= REVIEW_HIGH

    if unanimous and not in_review_band:
        status = "DECISIVE"
        reason = "unanimous_confident"
    elif not unanimous:
        status = "REVIEW"
        reason = f"split_votes_{sum(votes)}of{len(votes)}_real"
    else:
        status = "REVIEW"
        reason = "uncertain_avg_prob"

    return {
        "probs": probs,
        "votes_real": sum(votes),
        "avg_p_real": avg_p_real,
        "pred": pred,
        "label": "REAL" if pred == 1 else "FAKE",
        "status": status,
        "reason": reason,
    }


def main():
    device = torch_directml.device(0)
    print(f"Using Device: {device}")

    img_paths = collect_images(INPUT_FOLDER, IMAGE_PATHS, recursive=RECURSIVE)
    if not img_paths:
        print("No valid images found to evaluate.")
        return

    eval_transforms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    models = {}
    for name in ACTIVE_MODELS:
        ckpt_path = CHECKPOINTS[name]
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Missing checkpoint for {name}: {ckpt_path}")
        print(f"Loading {name} from {ckpt_path}...")
        models[name] = build_model(name, ckpt_path, device)

    face_detector = load_face_detector() if ENABLE_STAGE2_FACE_CROP else None
    if ENABLE_STAGE2_FACE_CROP:
        mode_msg = "OpenCV Face Detector + Center Fallback" if face_detector else "Center Crop Fallback (cv2 cascade unavailable)"
        print(f"Stage-2 REVIEW Face Crop: Enabled ({mode_msg})")

    print(f"\nUnseen Images Found: {len(img_paths)}")
    print(f"Ensemble Models ({len(ACTIVE_MODELS)}): {', '.join(ACTIVE_MODELS)}\n")

    rows = []
    start_time = time.time()

    with torch.no_grad():
        for img_path in tqdm(img_paths, desc="Running 5-Model Unseen Inference"):
            try:
                with Image.open(img_path) as im:
                    rgb_img = im.convert("RGB")
            except Exception as exc:
                print(f"\n[WARN] Skipping unreadable image {img_path}: {exc}")
                continue

            s1 = run_ensemble_on_pil(rgb_img, models, eval_transforms, device)

            s2_ran = False
            s2_crop_mode = ""
            s2_avg_real = ""
            s2_pred = ""
            s2_label = ""
            s2_status = ""
            s2_reason = ""
            s2_probs = {name: "" for name in ACTIVE_MODELS}

            if s1["status"] == "REVIEW" and ENABLE_STAGE2_FACE_CROP:
                s2_ran = True
                cropped_img, s2_crop_mode = crop_face_or_center(
                    rgb_img, face_detector, margin_ratio=FACE_MARGIN_RATIO
                )
                s2 = run_ensemble_on_pil(cropped_img, models, eval_transforms, device)
                s2_avg_real = round(s2["avg_p_real"], 6)
                s2_pred = s2["pred"]
                s2_label = s2["label"]
                s2_status = s2["status"]
                s2_reason = s2["reason"]
                for name in ACTIVE_MODELS:
                    s2_probs[name] = round(s2["probs"][name], 6)

            vote_summary = " ".join(
                f"{name[:6]}={'R' if s1['probs'][name] >= THRESHOLD else 'F'}({s1['probs'][name]:.2f})"
                for name in ACTIVE_MODELS
            )
            tag = s1["label"] if s1["status"] == "DECISIVE" else "REVIEW"
            extra = (
                f" -> S2[{s2_crop_mode}]: AvgReal={s2_avg_real:.2f} ({s2_label}, {s2_status})"
                if s2_ran
                else ""
            )
            print(
                f"[{tag:<6}] {os.path.basename(img_path):<45} | "
                f"AvgReal={s1['avg_p_real']:.2f} -> {s1['label']:<4} | "
                f"{vote_summary} ({s1['reason']}){extra}"
            )

            row = {
                "image": os.path.basename(img_path),
                "image_path": img_path,
                "s1_avg_p_real": round(s1["avg_p_real"], 6),
                "s1_pred": s1["pred"],
                "s1_predicted_class": s1["label"],
                "s1_status": s1["status"],
                "s1_reason": s1["reason"],
                "s1_votes_real": s1["votes_real"],
                "total_models": len(ACTIVE_MODELS),
            }
            for name in ACTIVE_MODELS:
                row[f"s1_p_real_{name}"] = round(s1["probs"][name], 6)

            row.update({
                "s2_ran": s2_ran,
                "s2_crop_mode": s2_crop_mode,
                "s2_avg_p_real": s2_avg_real,
                "s2_pred": s2_pred,
                "s2_predicted_class": s2_label,
                "s2_status": s2_status,
                "s2_reason": s2_reason,
            })
            for name in ACTIVE_MODELS:
                row[f"s2_p_real_{name}"] = s2_probs[name]

            rows.append(row)

    elapsed_sec = time.time() - start_time
    decisive_rows = [r for r in rows if r["s1_status"] == "DECISIVE"]
    review_rows = [r for r in rows if r["s1_status"] == "REVIEW"]
    s2_decisive_rows = [r for r in review_rows if r["s2_status"] == "DECISIVE"]

    print(f"\n=== Two-Stage Unseen Inference Complete in {elapsed_sec:.2f}s ===")
    print(f"Total Evaluated           : {len(rows)}")
    print(f"Stage-1 Decisive Calls    : {len(decisive_rows)}/{len(rows)}")
    print(f"Stage-1 Routed to REVIEW  : {len(review_rows)}/{len(rows)}")
    if ENABLE_STAGE2_FACE_CROP:
        print(f"Stage-2 Resolved Decisive : {len(s2_decisive_rows)}/{len(review_rows)} REVIEW items")

    if rows:
        with open(OUT_CSV, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved detailed predictions to {OUT_CSV}")


if __name__ == "__main__":
    main()