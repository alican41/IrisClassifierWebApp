from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import torch
from pydantic import BaseModel
from pathlib import Path
from model import IrisClassifier

# Initialize FastAPI app
app = FastAPI(title="Iris Classifier API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained model
MODEL_PATH = Path(__file__).parent / "iris_model.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = IrisClassifier().to(device)
if MODEL_PATH.exists():
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print(f"Model loaded from {MODEL_PATH}")
else:
    print(f"Warning: Model file not found at {MODEL_PATH}. Using untrained model.")

# Class names for iris species
IRIS_CLASSES = ["Setosa", "Versicolor", "Virginica"]

# Pydantic model for request
class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Pydantic model for response
class PredictionResult(BaseModel):
    predicted_class: str
    probabilities: dict
    confidence: float


@app.get("/")
async def get_root():
    """Serve the main HTML page"""
    return FileResponse("static/index.html", media_type="text/html")


@app.post("/predict")
async def predict(features: IrisFeatures):
    """
    Predict iris species based on input features
    
    - sepal_length: Sepal length in cm
    - sepal_width: Sepal width in cm
    - petal_length: Petal length in cm
    - petal_width: Petal width in cm
    """
    try:
        # Prepare input tensor
        input_data = torch.tensor(
            [[features.sepal_length, features.sepal_width, 
              features.petal_length, features.petal_width]], 
            dtype=torch.float32,
            device=device
        )
        
        # Make prediction
        with torch.no_grad():
            logits = model(input_data)
            probabilities = torch.softmax(logits, dim=1)
            predicted_idx = probabilities.argmax(dim=1).item()
            confidence = probabilities[0][predicted_idx].item()
        
        # Prepare response
        prob_dict = {
            IRIS_CLASSES[i]: float(probabilities[0][i].item()) 
            for i in range(len(IRIS_CLASSES))
        }
        
        return PredictionResult(
            predicted_class=IRIS_CLASSES[predicted_idx],
            probabilities=prob_dict,
            confidence=float(confidence)
        )
    
    except Exception as e:
        return {"error": str(e)}


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=9999)
