import numpy as np
import pickle
from tensorflow.keras.models import load_model

def load_resources(model_path="models/lstm_model.h5", scaler_path="models/scaler.pkl"):
    model = load_model(model_path)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

def predict_next_days(model, scaler, recent_values, days=10):
    seq_len = recent_values.shape[0]
    scaled = scaler.transform(recent_values.reshape(-1, 1))
    preds = []
    current = scaled.copy()

    for _ in range(days):
        input_seq = current[-seq_len:].reshape(1, seq_len, 1)
        pred_scaled = model.predict(input_seq)[0, 0]
        preds.append(pred_scaled)
        current = np.append(current, [[pred_scaled]], axis=0)

    preds = np.array(preds).reshape(-1, 1)
    preds = scaler.inverse_transform(preds)
    return preds.flatten()
