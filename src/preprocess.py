import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import pickle


def clean_numeric_column(series: pd.Series) -> pd.Series:
    """
    Cleans a numeric column by removing $, commas, and spaces,
    then converts it safely to float.
    """
    return series.astype(str).replace('[\$,]', '', regex=True).astype(float)


def create_sequences(values, seq_len=60):
    X, y = [], []
    for i in range(seq_len, len(values)):
        X.append(values[i - seq_len:i])
        y.append(values[i])
    return np.array(X), np.array(y)


def prepare_data(df, feature='Close', seq_len=60, test_split=0.2):
    """
    Prepares scaled sequential data for training/testing.
    Automatically cleans string-based numeric data.
    """
    # ✅ Clean the selected column values (remove $ or commas)
    if feature not in df.columns:
        raise ValueError(f"❌ Feature column '{feature}' not found in DataFrame. Available: {df.columns.tolist()}")

    values = clean_numeric_column(df[feature])

    # ✅ Reshape for scaler
    values = values.values.reshape(-1, 1)

    # ✅ Scale data
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)

    # ✅ Create training sequences
    X, y = create_sequences(scaled, seq_len)
    split = int(len(X) * (1 - test_split))

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # ✅ Save scaler for prediction use
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    print(f"✅ Data prepared successfully using '{feature}' column.")
    print(f"Training size: {len(X_train)}, Testing size: {len(X_test)}")
    return X_train, y_train, X_test, y_test, scaler
