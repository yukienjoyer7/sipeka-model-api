---
title: Food Spoilage Detection
emoji: 🍎
colorFrom: green
colorTo: red
sdk: docker
app_file: app.py
pinned: false
---

# Food Spoilage Detection API

An API that uses a fine-tuned Swin Transformer Tiny to classify fruits and vegetables as **fresh** or **spoiled**.

Live demo: [https://huggingface.co/spaces/crtal/siPeka-model-api](https://huggingface.co/spaces/crtal/siPeka-model-api)

## Endpoints

### `POST /predict`
Classify an image as fresh or spoiled.

**Request:** `multipart/form-data` with an image file (`.jpg`, `.jpeg`, `.png`, max 20 MB)

**Responses:**

```json
{ "prediction": "fresh", "confidence": 0.95, "status": "success", "model": "swin_transformer_tiny_finetuned" }
```
```json
{ "status": "ambiguous", "confidence": 0.61, "message": "...", "suggestion": "..." }
```
> `ambiguous` is returned when model confidence is below 0.70 — the image may not be a recognizable food item.

### `GET /health`
Returns `{"status": "ok"}` when the API is running.

## Run locally

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 7860
```

## Train

```bash
# Prepare data
python scripts/prepare_data.py

# Train (pick an arch: mobilenet | swin_t | swin_t_finetune | swin_s)
python scripts/train.py --arch swin_t_finetune --output models/spoilage_model_swin_finetuned.pth --epochs 20 --scheduler

# Evaluate
python scripts/evaluate.py --arch swin_t_finetune --weights models/spoilage_model_swin_finetuned.pth
```
