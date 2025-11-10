import numpy as np
import pandas as pd

# Создаём лаговые признаки для временного ряда. Возвращаем X, y и индексы
def create_lag_features(series: pd.Series, lags: int):
    df = pd.DataFrame({"value": series})
    
    # Создаем лаги
    for lag in range(1, lags + 1):
        df[f"lag_{lag}"] = df['value'].shift(lag)
    
    df = df.dropna()
    
    # Формируем матрицу признаков и целевую переменную
    feature_columns = [f"lag_{i}" for i in range(1, lags + 1)]
    X = df[feature_columns].values
    y = df['value'].values
    idx = df.index

    return X, y, idx