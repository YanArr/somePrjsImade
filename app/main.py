from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import numpy as np

from .core import load_model, extract_features

app = FastAPI(title="Music Genre Classifier")

GENRES = [
    "blues","classical","country","disco","hiphop",
    "jazz","metal","pop","reggae","rock"
]

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ("audio/wav","audio/x-wav","audio/wave"):
        raise HTTPException(status_code=415, detail="Upload a WAV file")

    X = extract_features(await file.read())
    proba = load_model().predict_proba(X)[0]
    idx   = int(np.argmax(proba))

    return JSONResponse({
        "genre": GENRES[idx],
        "probabilities": {g: float(p) for g, p in zip(GENRES, proba)}
    })

@app.get("/")
def root():
    return {"ok": True, "endpoints": ["/predict", "/docs"]}
