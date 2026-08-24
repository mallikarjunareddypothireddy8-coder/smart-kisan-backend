from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = Path(os.getenv("MODEL_PATH", ROOT / "artifacts" / "crop_disease_mobilenetv3.pt"))
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(8 * 1024 * 1024)))
REJECT_THRESHOLD = float(os.getenv("REJECT_THRESHOLD", "0.65"))
REJECT_MARGIN = float(os.getenv("REJECT_MARGIN", "0.15"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="Smart Kisan AI Crop Disease API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("CORS_ORIGINS", "*").split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

class JsonPredictionRequest(BaseModel):
    image: str = Field(min_length=20, description="Base64 image or data URL")
    lang: str = Field(default="en", max_length=8)


def load_artifacts() -> tuple[torch.nn.Module, dict[str, Any], transforms.Compose]:
    if not CHECKPOINT_PATH.exists():
        raise RuntimeError(f"Model checkpoint not found: {CHECKPOINT_PATH}")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    classes = checkpoint["classes"]
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(classes))
    model.load_state_dict(checkpoint["model"])
    model.eval().to(DEVICE)
    preprocess = transforms.Compose([
        transforms.Resize((int(checkpoint.get("image_size", 224)), int(checkpoint.get("image_size", 224)))),
        transforms.ToTensor(),
        transforms.Normalize(mean=checkpoint.get("mean", [0.485, 0.456, 0.406]), std=checkpoint.get("std", [0.229, 0.224, 0.225])),
    ])
    return model, checkpoint, preprocess


MODEL: torch.nn.Module | None = None
ARTIFACTS: dict[str, Any] | None = None
PREPROCESS: transforms.Compose | None = None


def ensure_model() -> tuple[torch.nn.Module, dict[str, Any], transforms.Compose]:
    global MODEL, ARTIFACTS, PREPROCESS
    if MODEL is None or ARTIFACTS is None or PREPROCESS is None:
        MODEL, ARTIFACTS, PREPROCESS = load_artifacts()
    return MODEL, ARTIFACTS, PREPROCESS


def parse_data_url(value: str) -> bytes:
    if "," in value and value.startswith("data:"):
        value = value.split(",", 1)[1]
    value = "".join(value.split())
    try:
        raw = base64.b64decode(value, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="image must be valid base64 or a data URL") from exc
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail=f"image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit")
    return raw


def read_image(raw: bytes) -> Image.Image:
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail=f"image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit")
    try:
        image = Image.open(io.BytesIO(raw))
        image = ImageOps.exif_transpose(image).convert("RGB")
        if image.width < 64 or image.height < 64:
            raise HTTPException(status_code=400, detail="image is too small; upload a clear crop leaf photo")
        return image
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="unsupported or corrupted image") from exc


def guidance(class_name: str, class_info: dict[str, Any]) -> dict[str, Any]:
    crop = class_info.get("crop", "Unknown crop")
    display = class_info.get("display_name", class_name)
    kind = class_info.get("kind", "disease")
    if kind == "healthy":
        return {
            "description": "No clear disease pattern was detected for the healthy-leaf class.",
            "cause": "The image is most similar to the healthy reference examples used during training.",
            "treatment": {"chemical": [], "biological": ["Continue routine crop monitoring and follow local agronomy guidance."], "prevention": ["Maintain field hygiene and inspect new symptoms early."]},
        }
    if kind == "disorder":
        return {
            "description": f"The image is most similar to the {display} reference class; nutrient disorders can resemble disease symptoms.",
            "cause": "Possible nutrient-related stress; confirm with crop history and, where practical, a soil or tissue test.",
            "treatment": {"chemical": [], "biological": ["Confirm the deficiency with a local agriculture officer before applying corrective inputs."], "prevention": ["Use balanced nutrition based on crop stage and soil-test guidance."]},
        }
    return {
        "description": f"The image is most similar to the {display} reference class for {crop}.",
        "cause": "The model identifies a visual pattern associated with this class; field confirmation is still required.",
        "treatment": {"chemical": [], "biological": ["Isolate visibly affected material where practical and consult a local agriculture officer for an approved treatment plan."], "prevention": ["Monitor nearby plants, maintain field hygiene, and avoid applying pesticides without label and local guidance."]},
    }


def predict(image: Image.Image) -> dict[str, Any]:
    model, checkpoint, preprocess = ensure_model()
    classes = checkpoint["classes"]
    class_info = checkpoint.get("class_info", {})
    tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    top_values, top_indices = torch.topk(probabilities, k=min(3, len(classes)))
    top_index = int(top_indices[0])
    top_probability = float(top_values[0])
    second_probability = float(top_values[1]) if len(top_values) > 1 else 0.0
    margin = top_probability - second_probability
    class_name = classes[top_index]
    info = class_info.get(class_name, {"crop": "Unknown crop", "display_name": class_name, "kind": "disease"})
    threshold = float(os.getenv("REJECT_THRESHOLD", str(checkpoint.get("reject_threshold", 0.85))))
    required_margin = float(os.getenv("REJECT_MARGIN", str(checkpoint.get("reject_margin", 0.15))))
    accepted = top_probability >= threshold and margin >= required_margin
    if not accepted:
        result_name = "Uncertain crop condition"
        result_crop = info.get("crop", "Unknown crop")
        details = {
            "description": "The model confidence or separation from the next class is too low for a reliable result.",
            "cause": "The photo may be unclear, outside the trained crop/classes, or visually different from the training examples.",
            "treatment": {"chemical": [], "biological": ["Retake a clear image of one leaf in natural light and consult a local agriculture officer if symptoms continue."], "prevention": ["Do not apply pesticide based on this low-confidence result."]},
        }
    else:
        result_name = info.get("display_name", class_name)
        result_crop = info.get("crop", "Unknown crop")
        details = guidance(class_name, info)
    top_k = [
        {"class_name": classes[int(idx)], "display_name": class_info.get(classes[int(idx)], {}).get("display_name", classes[int(idx)]), "probability": float(value)}
        for value, idx in zip(top_values, top_indices)
    ]
    probability = top_probability if accepted else 0.0
    return {
        "name": result_name,
        "crop": result_crop,
        "confidence": round(probability * 100),
        "accepted": accepted,
        "status": "ok" if accepted else "low_confidence",
        "top_k": top_k,
        "isRealResult": True,
        "model": "MobileNetV3-Small transfer-learning classifier",
        "details": details,
    }


def frontend_response(result: dict[str, Any], lang: str = "en") -> dict[str, Any]:
    details = result["details"]
    treatment = details["treatment"]
    chemical = treatment.get("chemical", [])
    biological = treatment.get("biological", [])
    prevention = treatment.get("prevention", [])
    suggestion = {
        "name": result["name"],
        "probability": result["confidence"] / 100,
        "details": {
            "local_name": result["name"],
            "description": details["description"],
            "cause": details["cause"],
            "treatment": {"chemical": chemical, "biological": biological, "prevention": prevention},
        },
    }
    return {
        "ok": True,
        "lang": lang,
        "result": {
            "crop": {"suggestions": [{"name": result["crop"]}]},
            "disease": {"suggestions": [suggestion]},
        },
        "prediction": result,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        _, checkpoint, _ = ensure_model()
        return {"ok": True, "model_loaded": True, "classes": len(checkpoint["classes"]), "device": str(DEVICE)}
    except Exception as exc:
        return {"ok": False, "model_loaded": False, "error": str(exc)}


@app.post("/predict")
async def predict_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    image = read_image(raw)
    result = predict(image)
    return frontend_response(result)


@app.post("/crop-health")
async def crop_health(payload: JsonPredictionRequest) -> dict[str, Any]:
    raw = parse_data_url(payload.image)
    image = read_image(raw)
    result = predict(image)
    return frontend_response(result, payload.lang)


@app.on_event("startup")
def warm_model() -> None:
    ensure_model()
