import os

import pandas as pd
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential

from preprocess import prepare_data


def build_model(input_shape):
    """
    Builds and compiles the LSTM model
    """
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1)
    ])

    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )

    return model


if __name__ == "__main__":

    # ===============================
    # LOAD DATASET
    # ===============================
    csv_path = "data/AAPL.csv"

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"CSV file not found at {csv_path}. Please run fetch_data.py first."
        )

    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    print("✅ Loaded dataset successfully!")

    # ===============================
    # CLEAN COLUMN NAMES
    # ===============================
    df.columns = [
        col.strip().replace('/', '_').replace(' ', '')
        for col in df.columns
    ]

    print("Cleaned column names:", df.columns.tolist())

    # ===============================
    # AUTO-DETECT PRICE COLUMN
    # ===============================
    feature_candidates = ['AdjClose', 'Close', 'Close_Last', 'ClosePrice']
    feature_col = None

    for col in feature_candidates:
        if col in df.columns:
            feature_col = col
            break

    if feature_col is None:
        raise ValueError(
            "❌ No valid closing price column found. "
            "Expected one of: AdjClose, Close, Close_Last, ClosePrice."
        )

    print(f"✅ Using feature column: {feature_col}")

    # ===============================
    # PREPARE DATA FOR LSTM
    # ===============================
    X_train, y_train, X_test, y_test, scaler = prepare_data(
        df,
        feature=feature_col,
        seq_len=60
    )

    print(f"📊 Training samples: {len(X_train)}")
    print(f"📊 Testing samples: {len(X_test)}")

    # ===============================
    # BUILD MODEL
    # ===============================
    model = build_model((X_train.shape[1], X_train.shape[2]))

    # ===============================
    # CALLBACKS
    # ===============================
    os.makedirs("models", exist_ok=True)

    checkpoint = ModelCheckpoint(
        "models/lstm_model.keras",   # Updated format (recommended)
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    # ===============================
    # TRAIN MODEL
    # ===============================
    print("🚀 Training started...")

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=20,
        batch_size=32,
        callbacks=[checkpoint, early_stopping],
        verbose=1
    )

    # ===============================
    # SAVE FINAL MODEL
    # ===============================
    model.save("models/lstm_model_final.keras")
    print("🎉 Model training completed successfully!")
    print("📁 Final model saved at: models/lstm_model_final.keras")