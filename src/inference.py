"""Single-image inference helpers."""
import torch
# load_model_for_inference is Member 2's helper
from src.experiments import load_model_for_inference


def load_model():
    return load_model_for_inference("models/final_model")


def predict_face(model, face_tensor, cfg, history):
    device = next(model.parameters()).device
    with torch.no_grad():
        scores = model(face_tensor.to(device))
        probs = torch.softmax(scores, 1)[0]
    history.append(probs)
    probs = torch.stack(list(history)).mean(0)
    confidence, index = probs.max(0)
    return cfg["classes"][index.item()], confidence.item()
