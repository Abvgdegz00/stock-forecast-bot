import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from utils.features import create_lag_features
from sklearn.preprocessing import StandardScaler

class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

# Обучение LSTM модели
def train_lstm(series, lags=10, epochs=1000, lr=0.001):
    scaler = StandardScaler()
    series_scaled = scaler.fit_transform(series.values.reshape(-1,1)).flatten()
    series_scaled_series = pd.Series(series_scaled, index=series.index)
    
    X, y, _ = create_lag_features(series_scaled_series, lags)
    X = X.astype(np.float32)
    y = y.astype(np.float32).reshape(-1,1)

    X_tensor = torch.from_numpy(X).unsqueeze(-1)
    y_tensor = torch.from_numpy(y)

    model = LSTMModel(input_size=1, hidden_size=64, num_layers=2)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        output = model(X_tensor)
        loss = criterion(output, y_tensor)
        loss.backward()
        optimizer.step()

    return model, scaler

# Прогноз
def predict_lstm(model, series, scaler, lags=10, horizon=30):
    model.eval()
    series_scaled = scaler.transform(series.values.reshape(-1,1)).flatten()
    
    last_vals = list(series_scaled)
    preds_scaled = []

    for i in range(horizon):
        x = np.array(last_vals[-lags:], dtype=np.float32).reshape(1, lags, 1)
        x_tensor = torch.from_numpy(x)
        with torch.no_grad():
            p = model(x_tensor).item()
        preds_scaled.append(p)
        last_vals.append(p)
    
    preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1,1)).flatten()
    
    return preds