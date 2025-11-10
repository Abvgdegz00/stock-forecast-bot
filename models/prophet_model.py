import pandas as pd
import numpy as np
from prophet import Prophet

# Обучение Prophet модели
def train_prophet(series):
    # Подготавливаем данные
    df = pd.DataFrame({'ds': series.index, 'y': series.values})
    
    # Создаем и обучаем модель
    model = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True, changepoint_prior_scale=0.05)
    model.fit(df)
    
    return model

# Прогноз
def predict_prophet(model, horizon=30):
    # Создаем фрейм для прогноза
    future = model.make_future_dataframe(periods=horizon, include_history=False)
    
    # Делаем прогноз
    forecast = model.predict(future)
    
    return forecast['yhat'].values