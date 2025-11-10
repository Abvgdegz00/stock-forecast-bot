import numpy as np
import xgboost as xgb
from utils.features import create_lag_features

# Обучение XGB модели
def train_xgb(series, lags=10, n_estimators=100, max_depth=3, learning_rate=0.1):
    X, y, idx = create_lag_features(series, lags)
    model = xgb.XGBRegressor(random_state=42)
    model.fit(X, y)
    return model

# Прогноз
def predict_xgb(model, series, lags=10, horizon=30):    
    last_values = list(series[-lags:])
    preds = []
    
    for i in range(horizon):
        x = np.array(last_values[-lags:]).reshape(1, -1)
        p = model.predict(x)[0]
        preds.append(p)
        last_values.append(p)
    
    return preds