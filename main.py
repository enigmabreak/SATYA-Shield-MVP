import os
import sys
import io
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HOME"] = os.path.join(os.path.dirname(__file__), "models_cache")

sys.path.append(os.path.join(os.path.dirname(__file__), 'GenD'))
from src.hf.modeling_gend import GenD

app = FastAPI(title="SATYA-Shield MVP")

model = None

@app.on_event("startup")
def load_model():
    global model
    print("Loading GenD model on CPU...")
    model = GenD.from_pretrained("yermandy/GenD_CLIP_L_14")
    model.eval()
    
    pos_emb = model.feature_extractor.vision_model.embeddings.position_embedding
    num_positions = pos_emb.weight.shape[0]
    model.feature_extractor.vision_model.embeddings.position_ids = torch.arange(num_positions).expand((1, -1))
    
    print("Model loaded successfully.")

from fastapi.responses import RedirectResponse

@app.get("/", include_in_schema=False)
def read_root():
    # Automatically redirect users from the root URL to the interactive Swagger UI
    return RedirectResponse(url="/docs")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        content = await file.read()
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {str(e)}")

    try:
        with torch.no_grad():
            tensor = model.feature_extractor.preprocess(image)
            tensor = tensor.unsqueeze(0) # Add batch dimension (1, C, H, W)
            
            logits = model(tensor)
            probs = logits.softmax(dim=-1)
            
            prob_real = float(probs[0][0].item())
            prob_fake = float(probs[0][1].item())
            
            risk_score = prob_fake * 100.0  # Percentage scale for easier reading
            
            return {
                "filename": file.filename,
                "risk_score_percentage": round(risk_score, 2),
                "probabilities": {
                    "real": round(prob_real, 4),
                    "fake": round(prob_fake, 4)
                }
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
