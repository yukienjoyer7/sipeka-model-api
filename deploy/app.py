from fastapi import FastAPI, File, UploadFile
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io

app = FastAPI(title="Food Spoilage Detection API (Swin)")

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Swin architecture
model = models.swin_t()
num_ftrs = model.head.in_features
model.head = nn.Linear(num_ftrs, 2)

# Load Swin weights
model.load_state_dict(torch.load("models/spoilage_model_swin_finetuned.pth", map_location=device))
model = model.to(device)
model.eval()

# Preprocessing transforms
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

CLASS_NAMES = ["fresh", "spoiled"]

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    
    # Preprocess
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        outputs = model(input_batch)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, index = torch.max(probabilities, 0)
    
    result = {
        "prediction": CLASS_NAMES[index.item()],
        "confidence": float(confidence.item()),
        "status": "success",
        "model": "swin_transformer_tiny"
    }
    
    return result

@app.get("/")
def read_root():
    return {"message": "Food Spoilage Detection API (Swin) is running. Use /predict to send an image."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
