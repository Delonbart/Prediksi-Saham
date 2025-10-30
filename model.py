# ============================================================
# MODEL.PY - HYBRID ARIMA + LSTM (Versi Final - Smooth & Flask Ready)
# ============================================================

import pandas as pd
import numpy as np
import warnings
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from pandas.tseries.offsets import BDay
from scipy.interpolate import make_interp_spline

warnings.filterwarnings("ignore")
np.random.seed(42)
import tensorflow as tf
tf.random.set_seed(42)

# ============================================================
# 🧩 Fungsi bantu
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

    # --- cari kolom tanggal ---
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
        raise ValueError("Kolom tanggal tidak ditemukan. Pastikan ada kolom date/tanggal.")

    # --- cari kolom harga penutupan ---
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
        raise ValueError("Kolom 'Close' atau 'Adj Close' tidak ditemukan.")

    # --- rapikan dataframe ---
    df = df.rename(columns={date_col: 'date', adj_col: 'adj_close'})
    df = df[['date', 'adj_close']].copy()
    df['date'] = pd.to_datetime(df['date'])
    df['adj_close'] = pd.to_numeric(df['adj_close'], errors='coerce')
    df = df.dropna().sort_values('date').reset_index(drop=True)

    if len(df) < 80:
        raise ValueError("Data terlalu sedikit. Minimal ~80 baris direkomendasikan.")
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
        raise ValueError("Tidak cukup residual untuk melatih LSTM (kurangi look_back atau tambah data).")

    X = X.reshape((X.shape[0], X.shape[1], 1))
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(look_back, 1)),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    es = EarlyStopping(monitor='loss', patience=8, restore_best_weights=True)
    model.fit(X, y, epochs=epochs, batch_size=16, verbose=0, callbacks=[es])
    return model, scaler

def _hybrid_predict(arima_fit, model_lstm, scaler_lstm, df_adj, look_back=60, forecast_days=60):
    arima_future = arima_fit.forecast(steps=forecast_days)
    last_resid = np.diff(df_adj[-(look_back + 1):]) if len(df_adj) >= look_back + 1 else np.zeros(look_back)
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


# ============================================================
# 🚀 Fungsi utama untuk proses model
# ============================================================

def process_file(filepath, epochs=50, forecast_horizons=[20, 40, 60]):
    df_raw = _read_file(filepath)
    df = _ensure_adj_close(df_raw)
    adj = df['adj_close'].values
    look_back = 60

    scaler_full = MinMaxScaler()
    scaled = scaler_full.fit_transform(adj.reshape(-1, 1))
    X_all, y_all = _create_dataset(scaled, look_back=look_back)
    train_size = int(len(X_all) * 0.8)

    if train_size < 10:
        raise ValueError("Data tidak cukup untuk split train/test.")

    arima_train_end = train_size + look_back
    train_data = df['adj_close'][:arima_train_end]
    test_data = df['adj_close'][arima_train_end:].reset_index(drop=True)

    # --- ARIMA ---
    arima_model = ARIMA(train_data, order=(3, 1, 2))
    arima_fit = arima_model.fit()
    pred_arima_test = arima_fit.forecast(steps=len(test_data)).reset_index(drop=True)

    # --- Residual ---
    residual = test_data.values - pred_arima_test.values

    try:
        model_lstm, scaler_lstm = _train_lstm_on_residuals(residual, look_back=look_back, epochs=epochs)
    except ValueError:
        diffs = np.diff(adj)
        if len(diffs) < look_back + 5:
            model_lstm = None
            scaler_lstm = None
        else:
            model_lstm, scaler_lstm = _train_lstm_on_residuals(diffs, look_back=look_back, epochs=epochs)

    results = {'charts': {}, 'tables': {}, 'stats': {}}

    # --- Hitung performa test ---
    if model_lstm is not None:
        rs = residual
        rs_scaled = scaler_lstm.transform(rs.reshape(-1, 1))
        x_test_lstm = []
        for i in range(look_back, len(rs_scaled)):
            x_test_lstm.append(rs_scaled[i - look_back:i, 0])
        if len(x_test_lstm) > 0:
            x_test_lstm = np.array(x_test_lstm).reshape((len(x_test_lstm), look_back, 1))
            pred_resid_scaled = model_lstm.predict(x_test_lstm, verbose=0)
            pred_resid = scaler_lstm.inverse_transform(pred_resid_scaled).flatten()
            pred_arima_aligned = pred_arima_test[look_back:look_back + len(pred_resid)]
            actual = test_data[look_back:look_back + len(pred_resid)].values
            min_len = min(len(pred_arima_aligned), len(pred_resid))
            hybrid_pred = pred_arima_aligned[:min_len].values + pred_resid[:min_len]
            actual = actual[:min_len]
            mae = mean_absolute_error(actual, hybrid_pred)
            mape = mean_absolute_percentage_error(actual, hybrid_pred) * 100
            rmse = np.sqrt(np.mean((actual - hybrid_pred) ** 2))
            if len(actual) > 0:
                ss_res = np.sum((actual - hybrid_pred) ** 2)
                ss_tot = np.sum((actual - np.mean(actual)) ** 2)
                r2_score_val = 1 - (ss_res / ss_tot) if ss_tot != 0 else None
            else:
                r2_score_val = None
        else:
            mae = mape = rmse = r2_score_val = None
    else:
        mae = mape = rmse = r2_score_val = None

    # --- Deteksi overfitting ---
    overfit_status = "Unknown"
    if mae is not None:
        try:
            train_pred_arima = arima_fit.predict()
            train_resid = train_data.values - train_pred_arima.values
            train_mae = np.mean(np.abs(train_resid))
            if train_mae == 0:
                overfit_status = "Unknown"
            else:
                ratio = (mae / train_mae) if train_mae > 0 else 1.0
                if ratio > 1.5:
                    overfit_status = "⚠️ Overfitting Detected"
                elif ratio < 0.6:
                    overfit_status = "⚠️ Underfitting Suspected"
                else:
                    overfit_status = "✅ Model Generalizes Well"
        except Exception:
            overfit_status = "Unknown"

    # ============================================================
    # 🔮 Forecast multi-horizon (20d, 40d, 60d)
    # ============================================================
    last_date = df['date'].iloc[-1]

    for horizon in forecast_horizons:
        arima_full = ARIMA(df['adj_close'], order=(3, 1, 2)).fit()
        arima_future = arima_full.forecast(steps=horizon)

        # --- Hybrid forecast ---
        if model_lstm is not None and scaler_lstm is not None:
            try:
                hybrid_future = _hybrid_predict(arima_full, model_lstm, scaler_lstm, df['adj_close'].values, look_back=look_back, forecast_days=horizon)
            except Exception:
                hybrid_future = np.array(arima_future)
        else:
            hybrid_future = np.array(arima_future)

        future_dates = pd.bdate_range(start=last_date + BDay(1), periods=horizon)

        # --- Smoothing seperti di Colab ---
        try:
            x_fore = np.arange(len(hybrid_future))
            x_smooth = np.linspace(0, len(hybrid_future) - 1, len(hybrid_future) * 3)
            spl = make_interp_spline(x_fore, hybrid_future, k=3)
            hybrid_smooth = spl(x_smooth)
            smooth_dates = [last_date + BDay(int(d) + 1) for d in np.linspace(0, horizon - 1, len(hybrid_smooth))]
        except Exception:
            hybrid_smooth = hybrid_future
            smooth_dates = future_dates

        # --- Confidence Interval ±5% ---
        upper_bound = hybrid_smooth * 1.05
        lower_bound = hybrid_smooth * 0.95

        # --- Plotly Chart ---
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df['date'], y=df['adj_close'], name='Historical',
                                 mode='lines', line=dict(color='#2E86AB', width=2)))
        fig.add_trace(go.Scatter(x=smooth_dates, y=hybrid_smooth, name=f'Forecast {horizon}d (Hybrid)',
                                 mode='lines', line=dict(color='#F18F01', width=3)))
        fig.add_trace(go.Scatter(x=smooth_dates, y=upper_bound, mode='lines', line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=smooth_dates, y=lower_bound, mode='lines', line=dict(width=0),
                                 fill='tonexty', fillcolor='rgba(241,143,1,0.2)', name='Confidence Interval'))

        stat_text = f"MAE: {mae:.4f if mae is not None else 'N/A'} | MAPE: {mape:.4f if mape is not None else 'N/A'}% | R²: {r2_score_val:.4f if r2_score_val is not None else 'N/A'}"
        fig.update_layout(title=f"Forecast {horizon} Days (Hybrid ARIMA-LSTM)<br>{stat_text}",
                          xaxis_title="Date", yaxis_title="Adj Close", template='plotly_white', height=520)

        chart_html = fig.to_html(full_html=False)

        # --- Tabel hasil ---
        table_df = pd.DataFrame({
            'Date': future_dates.strftime('%Y-%m-%d'),
            'Predicted': np.round(hybrid_future, 2),
            'Change': np.round(np.concatenate([[0], np.diff(hybrid_future)]), 2)
        })
        table_html = table_df.head(10).to_html(classes='table', index=False)

        # --- Statistik ---
        stats = {
            'Starting Price': f"{hybrid_future[0]:,.2f}",
            'Ending Price': f"{hybrid_future[-1]:,.2f}",
            'Min': f"{hybrid_future.min():,.2f}",
            'Max': f"{hybrid_future.max():,.2f}",
            'Mean': f"{hybrid_future.mean():,.2f}",
            'MAE_sample': f"{mae:.4f}" if mae is not None else "N/A",
            'MAPE_sample': f"{mape:.4f}%" if mape is not None else "N/A",
            'RMSE_sample': f"{rmse:.4f}" if rmse is not None else "N/A",
            'R2_sample': f"{r2_score_val:.4f}" if r2_score_val is not None else "N/A",
            'Overfit_Status': overfit_status
        }

        results['charts'][horizon] = chart_html
        results['tables'][horizon] = table_html
        results['stats'][horizon] = stats

    results['summary_table_html'] = df.tail(10).to_html(classes='table', index=False)
    return results


# ============================================================
# 🔗 Wrapper untuk Flask
# ============================================================
def run_model(filepath):
    """Wrapper agar mudah dipanggil dari Flask"""
    return process_file(filepath)
