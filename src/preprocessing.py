"""Image preprocessing helpers."""
import json
# preprocess_face is Member 2's helper
from src.experiments import preprocess_face


def load_config():
    with open("models/final_model/model_config.json") as f:
        return json.load(f)


def prepare_face(gray, x, y, w, h, cfg):
    face = gray[y:y + h, x:x + w]
    return preprocess_face(face, cfg)
