from app.services.ml_model import predict

def detect(features, meta=None):
    y, score = predict(features)
    return {
        "prediction": y,
        "score": score,
        "meta": meta or {}
    }
