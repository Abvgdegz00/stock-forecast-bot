import os
import pandas as pd
import yfinance as yf

# Скачиваем данные по тикеру через yfinance, оставляем только колонку Close, сохраняем в CSV и возвращает DataFrame
def download_ticker(ticker: str, period="2y", interval="1d", cache=True):
    os.makedirs("data", exist_ok=True)
    fn = f"data/{ticker}_{period}_{interval}.csv"

    # Если включен кэш и файл есть, читаем его
    if cache and os.path.exists(fn):
        df = pd.read_csv(fn, index_col=0, parse_dates=True)
        df.index.name = "Date"
        
        # Проверяем структуру колонок и берем только первый уровень
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        # Приводим колонку к float
        df['close'] = pd.to_numeric(df['close'], errors='coerce')
        df = df.dropna(subset=['close'])
        return df

    # Скачиваем данные с Yahoo Finance
    data = yf.download(ticker, period=period, interval=interval, auto_adjust=True)
    if data.empty:
        raise ValueError(f"No data for ticker {ticker}")

    # Упрощаем MultiIndex колонки до одного уровня
    if isinstance(data.columns, pd.MultiIndex):
        df = data[[('Close', ticker)]].copy()
        df.columns = ['close']
    else:
        df = data[['Close']].rename(columns={'Close': 'close'})
    
    df.index.name = "Date"

    # Сохраняем CSV
    df.to_csv(fn)
    return df

# Подготавливаем временной ряд из DataFrame: гарантируем float, индекс datetime и заполнение пропусков
def prepare_series(df: pd.DataFrame) -> pd.Series:
    s = pd.to_numeric(df['close'], errors='coerce')
    s.index = pd.to_datetime(df.index, errors='coerce')
    s = s[s.index.notna()]
    s = s.dropna()
    return s