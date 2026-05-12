---
title: Food Spoilage Detection
emoji: 🍎
colorFrom: green
colorTo: red
sdk: fastapi
app_file: app.py
pinned: false
---

# Food Spoilage Detection API

This API uses a MobileNetV2 model to detect whether fruits and vegetables are fresh or spoiled.

## Usage

### Endpoint: `POST /predict`
Send an image file as `multipart/form-data`.

**Example Request (curl):**
```bash
curl -X POST "https://<your-space-url>/predict" -F "file=@image.jpg"
```

**Response:**
```json
{
  "prediction": "fresh",
  "confidence": 0.95,
  "status": "success"
}
```
