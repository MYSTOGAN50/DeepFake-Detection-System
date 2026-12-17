import io
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import torch
from torchvision import transforms
from torchvision.models import (
    mobilenet_v3_small,
    mobilenet_v3_large,
    resnet50,
    efficientnet_b0,
    convnext_tiny,
)

app = FastAPI(title="5-Model Deepfake Detector")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = torch.device("cpu")  # or torch_directml.device(0) after testing stability
THRESHOLD = 0.50
REVIEW_LOW, REVIEW_HIGH = 0.35, 0.65

EVAL_TFM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

CHECKPOINTS = {
    "mobilenet_v3_small": "best_mobilenetv3_small_deepfake.pth",
    "mobilenet_v3_large": "best_mobilenetv3_large_deepfake.pth",
    "resnet50": "best_resnet50_deepfake.pth",
    "efficientnet_b0": "best_efficientnet_b0_deepfake.pth",
    "convnext_tiny": "best_convnext_tiny_deepfake.pth",
}


def extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for k in ("model_state_dict", "state_dict"):
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
    return ckpt


def load_all_models():
    builders = {
        "mobilenet_v3_small": (mobilenet_v3_small, "cls3"),
        "mobilenet_v3_large": (mobilenet_v3_large, "cls3"),
        "resnet50": (resnet50, "fc"),
        "efficientnet_b0": (efficientnet_b0, "cls1"),
        "convnext_tiny": (convnext_tiny, "cls_last"),
    }
    loaded = {}
    for name, (fn, head) in builders.items():
        m = fn(weights=None)
        if head == "cls3":
            m.classifier[3] = torch.nn.Linear(m.classifier[3].in_features, 1)
        elif head == "cls1":
            m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, 1)
        elif head == "cls_last":
            m.classifier[-1] = torch.nn.Linear(m.classifier[-1].in_features, 1)
        elif head == "fc":
            m.fc = torch.nn.Linear(m.fc.in_features, 1)

        ckpt = torch.load(CHECKPOINTS[name], map_location="cpu", weights_only=False)
        m.load_state_dict(extract_state_dict(ckpt))
        loaded[name] = m.to(DEVICE).eval()
    return loaded


MODELS = load_all_models()


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    rgb = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    tensor = EVAL_TFM(rgb).unsqueeze(0).to(DEVICE)

    probs = {}
    votes = []
    with torch.no_grad():
        for name, model in MODELS.items():
            p_real = float(torch.sigmoid(model(tensor)).squeeze().cpu().item())
            probs[name] = round(p_real, 4)
            votes.append(1 if p_real >= THRESHOLD else 0)

    avg_real = sum(probs.values()) / len(probs)
    label = "REAL" if avg_real >= THRESHOLD else "FAKE"
    unanimous = len(set(votes)) == 1
    uncertain = REVIEW_LOW <= avg_real <= REVIEW_HIGH
    status = "DECISIVE" if (unanimous and not uncertain) else "REVIEW"

    return {
        "filename": file.filename,
        "status": status,
        "predicted_class": label,
        "avg_p_real": round(avg_real, 4),
        "votes_real": sum(votes),
        "total_models": len(votes),
        "model_scores": probs,
    }