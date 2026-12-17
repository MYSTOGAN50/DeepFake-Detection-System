import os
import cv2
from PIL import Image

# ==========================================
# 1. CONFIGURATION
# ==========================================
TARGET_IMAGES = [
    r"H:\XAMPP\htdocs\Proj\Gpt\try\New folder\IMG20240908093451.jpg",
    r"H:\XAMPP\htdocs\Proj\Gpt\try\New folder\IMG_20220820_213220.jpg",
    r"H:\XAMPP\htdocs\Proj\Gpt\try\New folder\f_462500_1986-02-21_2013.jpg",
    r"H:\XAMPP\htdocs\Proj\Gpt\try\New folder\r_00619.jpg",
    r"H:\XAMPP\htdocs\Proj\Gpt\try\New folder\r_00894.jpg",
]

OUTPUT_DIR = r"H:\XAMPP\htdocs\Proj\Gpt\try\New folder\cropped_faces"
PADDING_RATIO = 0.25  # Adds 25% breathing room around the detected face box

os.makedirs(OUTPUT_DIR, exist_ok=True)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ==========================================
# 2. CROP FACES
# ==========================================
for img_path in TARGET_IMAGES:
    if not os.path.isfile(img_path):
        print(f"⚠️ Missing file: {img_path}")
        continue

    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        print(f"⚠️ Could not read image: {img_path}")
        continue

    h, w, _ = img_bgr.shape
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

    fname = os.path.basename(img_path)
    out_path = os.path.join(OUTPUT_DIR, fname)

    if len(faces) > 0:
        # Pick the largest detected face (by area)
        x, y, fw, fh = max(faces, key=lambda box: box[2] * box[3])
        pad_x = int(fw * PADDING_RATIO)
        pad_y = int(fh * PADDING_RATIO)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + fw + pad_x)
        y2 = min(h, y + fh + pad_y)

        crop_bgr = img_bgr[y1:y2, x1:x2]
        mode = f"FaceBox({fw}x{fh})"
    else:
        # Fallback center square crop if Haar detector misses a tilted/stylized face
        side = min(h, w)
        cx, cy = w // 2, h // 2
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        crop_bgr = img_bgr[y1:y1 + side, x1:x1 + side]
        mode = "CenterFallback"

    cv2.imwrite(out_path, crop_bgr)
    print(f"✅ Saved [{mode}] -> {out_path}")