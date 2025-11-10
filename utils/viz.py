import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import os

def plot_history_forecast(history: pd.Series, forecast: pd.Series, out_path: str, best_model_name: str):
    plt.figure(figsize=(12,6))
    plt.plot(history.index, history.values, label="Исторические данные", linewidth=2, color='blue')

    # Соединяем последнюю точку истории с первой точкой прогноза
    last_hist_point = (history.index[-1], history.values[-1])
    first_forecast_point = (forecast.index[0], forecast.values[0])
    plt.plot([last_hist_point[0], first_forecast_point[0]],
             [last_hist_point[1], first_forecast_point[1]],
             color='red', linewidth=1, linestyle='--')

    plt.plot(forecast.index, forecast.values, linestyle='--', linewidth=1, color='red',
             label=f"Прогноз на {len(forecast)} дней (модель: {best_model_name.upper()})")

    plt.axvline(history.index[-1], color='gray', linestyle=':', alpha=0.7, label='Текущий день')
    plt.legend()
    plt.title("История цен и прогноз на 30 дней")
    plt.xlabel("Дата")
    plt.ylabel("Цена")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Надёжная запись
    with open(out_path, "wb") as f:
        plt.savefig(f, format='png', dpi=100)
        f.flush()
        os.fsync(f.fileno())
    plt.close('all')