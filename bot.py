import os
import time
import nest_asyncio
nest_asyncio.apply()
import logging
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

from telegram import Update
from telegram import InputFile
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes

# Импорт утилит и моделей
import config
from utils.data_loader import download_ticker, prepare_series
from utils.viz import plot_history_forecast
from utils.metrics import rmse, mape
from models.xgb_model import train_xgb, predict_xgb
from models.prophet_model import train_prophet, predict_prophet
from models.lstm_model import train_lstm, predict_lstm

# Настройка логирования
logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO)

# Приветственное сообщение
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Привет! Используй команду:\n/predict TICKER AMOUNT\nПример: '/predict MSFT 10000'")

# Помощь
async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await start(update, context)

# Парсим аргументы команды /predict
def parse_predict_args(args):
    if len(args) < 2:
        raise ValueError("Неверное количество аргументов")
    ticker = args[0].upper()
    amount = float(args[1])
    return ticker, amount

# Записываем данные о сессии в лог
def log_session(user_id, ticker, amount, best_model_name, metric_value, est_profit):
    line = f"{user_id},{datetime.utcnow().isoformat()},{ticker},{amount},{best_model_name},{metric_value},{est_profit}\n"
    with open(config.LOG_FILE, "a") as f:
        f.write(line)

# Находим локальные минимумы (покупка) и максимумы (продажа)
def find_trade_signals(forecast_series):
    arr = forecast_series.values
    peaks, _ = find_peaks(arr)
    troughs, _ = find_peaks(-arr)
    dates = forecast_series.index
    sells = [(dates[i], arr[i]) for i in peaks]
    buys = [(dates[i], arr[i]) for i in troughs]
    return buys, sells

# Вычисляем ориентировочную прибыль при следовании сигналам
def compute_estimated_profit(buys, sells, invest_amount):
    if not buys or not sells:
        return 0.0
    profit = 0.0
    cash = invest_amount
    b_idx = 0
    s_idx = 0
    while b_idx < len(buys) and s_idx < len(sells):
        if sells[s_idx][0] <= buys[b_idx][0]:
            s_idx += 1
            continue
        buy_price = buys[b_idx][1]
        sell_price = sells[s_idx][1]
        shares = cash / buy_price
        gain = shares * (sell_price - buy_price)
        profit += gain
        cash += gain
        b_idx += 1
        s_idx += 1
    return float(profit)

# Обучаем три модели и выбираем лучшую по RMSE
def run_models_and_select(series):
    n = len(series)
    split = int(n * (1 - config.TEST_SIZE))
    train = series.iloc[:split]
    test = series.iloc[split:]
    results = {}

    # XGBoost
    xgb = train_xgb(train, lags=config.LAG_DAYS)
    y_pred_xgb = predict_xgb(xgb, train, lags=config.LAG_DAYS, horizon=len(test))
    results['xgb'] = {'model': xgb,
                     'rmse': rmse(test.values, y_pred_xgb),
                     'mape': mape(test.values, y_pred_xgb)}

    # Prophet
    prophet_model = train_prophet(train)
    y_pred_prophet = predict_prophet(prophet_model, horizon=len(test))
    results['prophet'] = {
                    'model': prophet_model,
                    'rmse': rmse(test.values, y_pred_prophet),
                    'mape': mape(test.values, y_pred_prophet)}

    # LSTM
    lstm_model, lstm_scaler = train_lstm(train, lags=config.LAG_DAYS, epochs=10)
    y_pred_lstm = predict_lstm(lstm_model, train, lstm_scaler, lags=config.LAG_DAYS, horizon=len(test))
    results['lstm'] = {'model': (lstm_model, lstm_scaler),
                       'rmse': rmse(test.values, y_pred_lstm),
                       'mape': mape(test.values, y_pred_lstm)}

    best_name = min(results, key=lambda k: results[k]['rmse'])
    
    return results, best_name

# Строим прогноз на будущее для указанной модели
def forecast_with_best(results, model_name, series):
    horizon = config.FORECAST_HORIZON
    last_date = series.index[-1]
    future_index = pd.bdate_range(last_date + pd.Timedelta(days=1), periods=horizon)

    if model_name == 'xgb':
        model = results['xgb']['model']
        preds = predict_xgb(model, series, lags=config.LAG_DAYS, horizon=horizon)
    elif model_name == 'prophet':
        model = results['prophet']['model']
        preds = predict_prophet(model, horizon=horizon)
        preds = np.array(preds, dtype=float)
    elif model_name == 'lstm':
        model, scaler = results['lstm']['model']
        preds = predict_lstm(model, series, scaler, lags=config.LAG_DAYS, horizon=horizon)
    else:
        raise ValueError("No such model")

    return pd.Series(preds, index=future_index)

# Команда /predict
async def predict_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    args = context.args
    if not args:
        await update.message.reply_text("Нужно: /predict TICKER AMOUNT")
        return

    try:
        ticker, amount = parse_predict_args(args)
        await update.message.reply_text(f"Загрузка данных для {ticker}...")
        df = download_ticker(ticker, period="2y")
        series = prepare_series(df)

        await update.message.reply_text("Обучение моделей...")
        results, best_name = run_models_and_select(series)

        # Прогноз по лучшей модели
        fc_best = forecast_with_best(results, best_name, series)
        
        # Отправляем результаты
        buys, sells = find_trade_signals(fc_best)
        est_profit = compute_estimated_profit(buys, sells, amount)

        # Логирование
        metric_value = results[best_name]['rmse']
        log_session(chat_id, ticker, amount, best_name, metric_value, est_profit)

        # Текущая цена
        current_price = float(series.iloc[-1])

        header1 = f"Лучшая модель по RMSE: {best_name.upper()}, с результатом: {metric_value:.2f}\n\n"
        await update.message.reply_text(header1)
        header2 = f"Прогноз на {config.FORECAST_HORIZON} дн.\n\n"
        await update.message.reply_text(header2)
        
        text = ""
        for model_name, data in results.items():
            if model_name == best_name:
                fc = fc_best
            else:
                fc = forecast_with_best(results, model_name, series)
            forecast_price = float(fc.iloc[-1])
            change_pct = (forecast_price - current_price) / current_price * 100.0
            text += f"- {model_name.upper()}: {forecast_price:.2f} ({change_pct:.2f}% от текущей)\n"

        text += f"\nРекомендации (по локальным экстремумам, лучшая модель: {best_name.upper()}):\n"
        if buys:
            text += f"Покупать на днях: {', '.join([d[0].strftime('%Y-%m-%d') for d in buys[:5]])}\n"
        else:
            text += "Покупательных сигналов не найдено.\n"
        if sells:
            text += f"Продавать на днях: {', '.join([d[0].strftime('%Y-%m-%d') for d in sells[:5]])}\n"
        else:
            text += "Сигналов на продажу не найдено.\n"
        text += f"\nОриентировочная прибыль при следовании сигналам: {est_profit:.2f} (на начальную сумму {amount})\n"

        await update.message.reply_text(text)

        # Отправляем график
        await send_plot_async(update, series, fc_best, best_name, ticker, amount)

    except Exception as e:
        logging.exception("Ошибка в predict")
        await update.message.reply_text(f"Ошибка: {e}")

# Отправка графика в отдельном асинхронном вызове
async def send_plot_async(update, series, forecast, best_model_name, ticker, amount):
    try:
        os.makedirs("plots", exist_ok=True)
        plot_path = f"plots/{ticker}_{int(amount)}.png"

        # Строим график
        plot_history_forecast(series, forecast, plot_path, best_model_name)

        # Ждем пока matplotlib запишет файл
        for _ in range(20):
            if os.path.exists(plot_path) and os.path.getsize(plot_path) > 1000:
                break
            time.sleep(0.3)

        # Отправляем когда файл готов
        with open(plot_path, 'rb') as f:
            await update.message.reply_photo(InputFile(f))

        logging.info(f"График {plot_path} успешно отправлен.")

    except Exception as e:
        logging.exception("Ошибка при отправке графика")
        await update.message.reply_text(f"Ошибка при отправке графика: {e}")

# Запуск бота
async def main():
    token = config.TELEGRAM_TOKEN
    app = ApplicationBuilder().token(token).read_timeout(60).write_timeout(60).pool_timeout(60).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("predict", predict_command))
    await app.run_polling()

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())