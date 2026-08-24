# Smart Kisan AI — Real Crop Disease Detection Backend

This backend provides a trainable image-classification model and a FastAPI inference service for the six crops selected for Smart Kisan AI: **chilli, cotton, groundnut, maize, rice, and tomato**.

The implementation uses transfer learning with MobileNetV3-Small. The current baseline was trained on 18,567 images from the CC BY 4.0 [15 Crop and 45 Disease and Healthy dataset](https://data.mendeley.com/datasets/8fr7grr73p/1), restricted to 18 classes across the six target crops. The dataset manifest contains 12,990 training images, 2,779 validation images, and 2,798 test images.

> The current result is a research baseline, not a guaranteed field diagnosis. The API returns “low confidence” when the model is not sufficiently certain, and the frontend should continue to display “possible disease” and recommend local agronomy confirmation.

## What is included

`prepare_dataset.py` audits the downloaded archive, validates image files, selects the six-crop classes, and writes a reproducible CSV manifest. `train.py` trains the classifier with augmentation, transfer learning, validation tracking, and a held-out test report. `app.py` serves the trained model through FastAPI with image validation, top-k predictions, confidence rejection, and a frontend-compatible response shape. `netlify/functions/crop-health.js` is an optional proxy that lets the existing Netlify frontend keep calling `/.netlify/functions/crop-health` while forwarding requests to the FastAPI service.

## Model scope

| Crop | Included classes |
|---|---|
| Chilli | Healthy leaf, nutrition deficiency, white spot |
| Cotton | Healthy leaf, bacterial blight, curl virus |
| Groundnut | Healthy leaf, late leaf spot, nutrition deficiency |
| Maize | Healthy leaf, leaf spot, streak virus |
| Rice | Healthy, brown spot, leaf blast |
| Tomato | Healthy, leaf blight, Septoria leaf spot |

The class names come from the source archive and are preserved in `data/processed/labels.json`. Treatment text in the API is intentionally conservative; it does not invent pesticide names or dosage instructions. Extend `guidance()` only with verified local agronomy content.

## Local setup

The downloaded archive is not required to serve the API after the model checkpoint has been created. To prepare a new copy of the dataset, place the Mendeley archive at `data/six_crop_dataset.zip`, then run:

```bash
unzip -q data/six_crop_dataset.zip -d data/outer
# Extract the nested leaf archive into data/six_crop_leaf_dataset/
python3 prepare_dataset.py
```

Install the Python dependencies and start the API:

```bash
python3 -m pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

Check the service:

```bash
curl http://127.0.0.1:8000/health
```

The expected response contains `model_loaded: true` and `classes: 18`.

## Retraining

The checked-in checkpoint was produced with the following full-dataset baseline command:

```bash
python3 train.py --epochs 3 --batch-size 64
```

For a faster development run, limit the number of images selected from each class:

```bash
python3 train.py --epochs 2 --max-images-per-class 300 --batch-size 32
```

The best validation checkpoint is written to `artifacts/crop_disease_mobilenetv3.pt`, and the evaluation report is written to `artifacts/training_report.json`.

The current full-dataset baseline achieved **88.06% accuracy on the 2,798-image held-out test split**. A separate calibration pass found that accepting only predictions with confidence at least **0.85** retained about **58.8% coverage** at about **98.2% accepted accuracy** on this in-domain test set. This is not field accuracy and does not measure unknown crops; the threshold should be re-tuned after collecting independent phone-camera field images. The next validation step should be a separate field-photo test set collected from the actual regions and phone conditions where AgriMitra will be used.

## API endpoints

### Multipart upload

```bash
curl -X POST http://localhost:8000/predict \\
  -F 'file=@/path/to/leaf.jpg'
```

### Frontend-compatible JSON data URL

The deployed frontend currently posts JSON to `/.netlify/functions/crop-health` with `{ "image": "data:image/jpeg;base64,...", "lang": "en" }`. The FastAPI-compatible request is:

```json
{
  "image": "data:image/jpeg;base64,<base64-image>",
  "lang": "en"
}
```

Send it to:

```text
POST https://YOUR_BACKEND_DOMAIN/crop-health
Content-Type: application/json
```

The response contains both the existing nested shape and a richer `prediction` object:

```json
{
  "ok": true,
  "lang": "en",
  "result": {
    "crop": { "suggestions": [{ "name": "Chilli" }] },
    "disease": {
      "suggestions": [{
        "name": "Chilli white spot",
        "probability": 0.82,
        "details": {
          "local_name": "Chilli white spot",
          "description": "...",
          "cause": "...",
          "treatment": {
            "chemical": [],
            "biological": ["..."],
            "prevention": ["..."]
          }
        }
      }]
    }
  },
  "prediction": {
    "name": "Chilli white spot",
    "crop": "Chilli",
    "confidence": 82,
    "accepted": true,
    "status": "ok",
    "top_k": [],
    "isRealResult": true
  }
}
```

When confidence is insufficient, the API returns `status: "low_confidence"`, `accepted: false`, and `name: "Uncertain crop condition"`. The client must not convert that result into a definitive disease name.

## Connecting the existing Netlify frontend

The deployed AgriMitra frontend currently uses a Netlify Function path, so the least disruptive integration is to copy `netlify/functions/crop-health.js` into the frontend repository and configure this environment variable in Netlify:

```text
CROP_HEALTH_API_URL=https://YOUR_CLOUD_RUN_SERVICE_URL
```

The proxy forwards the existing request body to `${CROP_HEALTH_API_URL}/crop-health`, so the current frontend request shape can remain unchanged. Alternatively, update the frontend bundle’s crop-health request URL to call `${VITE_API_URL}/crop-health` directly and set `VITE_API_URL` to the FastAPI service URL.

Use `https://agriraksha.netlify.app` as the allowed CORS origin in production. The container defaults to this origin through `CORS_ORIGINS`.

## Docker and Cloud Run

Build and run locally:

```bash
docker build -t smart-kisan-crop-health .
docker run --rm -p 8080:8080 \\
  -e CORS_ORIGINS=https://agriraksha.netlify.app \\
  smart-kisan-crop-health
```

The container listens on the platform-provided `PORT` and uses one worker so the model is loaded once per container. For Cloud Run, deploy the container and set `CORS_ORIGINS` to the final frontend origin. Keep the service authenticated or rate-limited if it is not intended to be public.

## Responsible validation roadmap

A real field system needs more than a high score on one published archive. The next model-development cycle should collect independent phone images for each crop and class, include healthy leaves and non-target plants, measure per-class recall and calibration, test low-light and cluttered backgrounds, and maintain a manual-review path for uncertain cases. Do not ship chemical treatment recommendations until they are reviewed against current local agricultural guidance.
