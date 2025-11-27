# ============================================================
# MODEL.PY - HYBRID ARIMA + LSTM (Deterministic Version)
# ============================================================

import os
# ---- Disable GPU (cuDNN LSTM not deterministic) ----
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf
tf.random.set_seed(42)
# ---- Force TensorFlow deterministic ----
tf.config.experimental.enable_op_determinism()

import pandas as pd
import numpy as np
import warnings
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
from pandas.tseries.offsets import BDay
from scipy.interpolate import make_interp_spline
import joblib
import pickle
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

warnings.filterwarnings("ignore")
np.random.seed(42)

# ============================================================
# 🧩 Helper Functions
# ============================================================

def _read_file(filepath):
    if filepath.lower().endswith('.csv'):
        df = pd.read_csv(filepath)
    else:
        df = pd.read_excel(filepath)
    return df

def _ensure_adj_close(df):
    cols = {c.lower().strip(): c for c in df.columns}
    lowcols = set([c.lower() for c in df.columns])

    date_col = None
    for candidate in ['date', 'tanggal', 'ds', 'day']:
        if candidate in lowcols:
            date_col = cols[candidate]
            break
    if date_col is None:
        for c in df.columns:
            if np.issubdtype(df[c].dtype, np.datetime64):
                date_col = c
                break
    if date_col is None:
        raise ValueError("Kolom tanggal tidak ditemukan.")

    adj_candidates = ['adj_close', 'adj close', 'adjclose', 'adjusted close', 'close']
    adj_col = None
    for cand in adj_candidates:
        if cand in lowcols:
            adj_col = cols[cand]
            break
    if adj_col is None:
        for c in df.columns:
            if 'close' in c.lower():
                adj_col = c
                break
    if adj_col is None:
        raise ValueError("Kolom 'Close' tidak ditemukan.")

    df = df.rename(columns={date_col: 'date', adj_col: 'adj_close'})
    df = df[['date', 'adj_close']].copy()
    df['date'] = pd.to_datetime(df['date'])
    df['adj_close'] = pd.to_numeric(df['adj_close'], errors='coerce')
    df = df.dropna().sort_values('date').reset_index(drop=True)

    if len(df) < 80:
        raise ValueError("Data minimal 80 baris.")
    return df

def _create_dataset(series, look_back=60):
    X, y = [], []
    for i in range(len(series) - look_back - 1):
        X.append(series[i:(i + look_back)])
        y.append(series[i + look_back])
    return np.array(X), np.array(y)

def _train_lstm_on_residuals(residual, look_back=60, epochs=100):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(residual.reshape(-1, 1))

    X, y = [], []
    for i in range(look_back, len(scaled)):
        X.append(scaled[i - look_back:i, 0])
        y.append(scaled[i, 0])
    X, y = np.array(X), np.array(y)

    if len(X) == 0:
        raise ValueError("Residual tidak cukup untuk training.")

    X = X.reshape((X.shape[0], X.shape[1], 1))

    # ---- Deterministic LSTM (NO DROPOUT) ----
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(look_back, 1)),
        LSTM(32),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse')
    es = EarlyStopping(monitor='loss', patience=8, restore_best_weights=True)

    model.fit(X, y, epochs=epochs, batch_size=16, verbose=0, callbacks=[es])
    return model, scaler

def _hybrid_predict(arima_fit, model_lstm, scaler_lstm, df_adj, look_back=60, forecast_days=60):
    arima_future = arima_fit.forecast(steps=forecast_days)

    if len(df_adj) >= look_back + 1:
        last_resid = np.diff(df_adj[-(look_back + 1):])
    else:
        last_resid = np.zeros(look_back)

    last_resid_scaled = scaler_lstm.transform(last_resid.reshape(-1, 1)).flatten().tolist()
    window = last_resid_scaled.copy()
    future_resid_scaled = []

    for _ in range(forecast_days):
        x_in = np.array(window[-look_back:]).reshape(1, look_back, 1)
        yhat = model_lstm.predict(x_in, verbose=0)
        val = float(yhat[0, 0])
        future_resid_scaled.append(val)
        window.append(val)

    future_resid = scaler_lstm.inverse_transform(np.array(future_resid_scaled).reshape(-1, 1)).flatten()
    hybrid_future = np.array(arima_future) + future_resid
    return hybrid_future

def _save_model(model, scaler, arima_fit, model_path):
    model.save(f"{model_path}_lstm.h5")
    joblib.dump(scaler, f"{model_path}_scaler.pkl")
    joblib.dump(arima_fit, f"{model_path}_arima.pkl")

def _load_model(model_path):
    from tensorflow.keras.models import load_model
    model = load_model(f"{model_path}_lstm.h5")
    scaler = joblib.load(f"{model_path}_scaler.pkl")
    arima_fit = joblib.load(f"{model_path}_arima.pkl")
    return model, scaler, arima_fit

def _save_model_per_stock(model, scaler, arima_fit, stock_name):
    model_path = os.path.join('Hybrid_Model_Saham', stock_name)
    os.makedirs(model_path, exist_ok=True)
    model.save(os.path.join(model_path, f'{stock_name}_lstm.h5'))
    joblib.dump(scaler, os.path.join(model_path, f'{stock_name}_scaler.pkl'))
    joblib.dump(arima_fit, os.path.join(model_path, f'{stock_name}_arima.pkl'))

def _load_model_per_stock(stock_name):
    from tensorflow.keras.models import load_model
    model_path = os.path.join('Hybrid_Model_Saham', stock_name)
    model = load_model(os.path.join(model_path, f'{stock_name}_lstm.h5'))
    scaler = joblib.load(os.path.join(model_path, f'{stock_name}_scaler.pkl'))
    arima_fit = joblib.load(os.path.join(model_path, f'{stock_name}_arima.pkl'))
    return model, scaler, arima_fit

def _save_prediction_results(results, stock_name):
    results_path = os.path.join('Hybrid_Model_Saham', f'{stock_name}_results.pkl')
    os.makedirs('Hybrid_Model_Saham', exist_ok=True)
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)

def _save_model_and_results(model, scaler, arima_fit, results, stock_name):
    model_path = os.path.join('Hybrid_Model_Saham', stock_name)
    os.makedirs(model_path, exist_ok=True)

    # Commented out model saving logic
    # model.save(os.path.join(model_path, f'{stock_name}_lstm.h5'))
    # joblib.dump(scaler, os.path.join(model_path, f'{stock_name}_scaler.pkl'))
    # joblib.dump(arima_fit, os.path.join(model_path, f'{stock_name}_arima.pkl'))

    # Save results only
    results_path = os.path.join(model_path, f'{stock_name}_results.pkl')
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)

# ============================================================
# 🚀 MAIN PROCESSING FUNCTION
# ============================================================

def process_file(filepath, epochs=50, forecast_horizons=[20, 40, 60], stock_name='default_stock'):
    logging.info(f'Starting process for stock: {stock_name}')
    df_raw = _read_file(filepath)
    logging.info(f'Data read successfully for {stock_name}, shape: {df_raw.shape}')

    df = _ensure_adj_close(df_raw)
    logging.info(f'Data preprocessed successfully for {stock_name}, shape: {df.shape}')

    adj = df['adj_close'].values
    look_back = 60

    scaler_full = MinMaxScaler()
    scaled = scaler_full.fit_transform(adj.reshape(-1, 1))
    logging.info(f'Data normalized successfully for {stock_name}')

    X_all, y_all = _create_dataset(scaled, look_back=look_back)
    logging.info(f'Dataset created successfully for {stock_name}, X shape: {X_all.shape}, y shape: {y_all.shape}')

    train_size = int(len(X_all) * 0.8)
    if train_size < 10:
        raise ValueError("Data tidak cukup untuk train/test.")

    arima_train_end = train_size + look_back
    train_data = df['adj_close'][:arima_train_end]
    test_data = df['adj_close'][arima_train_end:].reset_index(drop=True)

    logging.info(f'Train-test split completed for {stock_name}, train size: {len(train_data)}, test size: {len(test_data)}')

    # ---- Check if model exists ----
    try:
        model_lstm, scaler_lstm, arima_fit = _load_model_per_stock(stock_name)
        logging.info(f'Model loaded successfully for {stock_name}')
    except:
        logging.info(f'Model not found for {stock_name}, training new model')
        # ---- ARIMA ----
        arima_model = ARIMA(train_data, order=(3, 1, 2))
        arima_fit = arima_model.fit()
        logging.info(f'ARIMA model trained successfully for {stock_name}')

        pred_arima_test = arima_fit.forecast(steps=len(test_data)).reset_index(drop=True)
        residual = test_data.values - pred_arima_test.values
        logging.info(f'Residuals calculated successfully for {stock_name}')

        try:
            model_lstm, scaler_lstm = _train_lstm_on_residuals(residual, look_back=look_back, epochs=epochs)
            logging.info(f'LSTM model trained successfully for {stock_name}')
        except ValueError:
            diffs = np.diff(adj)
            if len(diffs) < look_back + 5:
                model_lstm = None
                scaler_lstm = None
                logging.warning(f'Not enough data to train LSTM for {stock_name}')
            else:
                model_lstm, scaler_lstm = _train_lstm_on_residuals(diffs, look_back=look_back, epochs=epochs)
                logging.info(f'LSTM model trained successfully on diffs for {stock_name}')

    results = {'charts': {}, 'tables': {}, 'stats': {}}
    logging.info(f'Predictions generated successfully for {stock_name}')

    # ---- Save models and results ----
    _save_model_and_results(model_lstm, scaler_lstm, arima_fit, results, stock_name)
    logging.info(f'Model and results saved successfully for {stock_name}')

    return results

# ============================================================
# 🔗 Wrapper for Flask
# ============================================================
def run_model(filepath):
    return process_file(filepath)
