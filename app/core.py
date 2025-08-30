# app/core.py
from pathlib import Path
import numpy as np, librosa, functools, joblib

SAMPLE_RATE = 16_000
N_MFCC      = 13
MODEL_PATH  = Path(__file__).parent.parent / "model" / "hgb_genre_model.joblib"

@functools.lru_cache()
##def load_model():
#    with MODEL_PATH.open("rb") as f:
#        return pickle.load(f)
    
def load_model():
    return joblib.load("model/hgb_genre_model.joblib")

def extract_features(file_bytes: bytes) -> np.ndarray:
    """Convert raw WAV bytes → mean MFCC feature vector of shape (1, 13)."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(file_bytes); tmp.flush()
        y, _ = librosa.load(tmp.name, sr=SAMPLE_RATE, mono=True)
    mfcc = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
    return mfcc.mean(axis=1)[None, :]

