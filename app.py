"""
Flask app: Full Hybrid ARIMA + LSTM with external HTML templates
Modified to use templates/index.html and templates/results.html

Requirements:
  pip install flask pandas numpy scikit-learn statsmodels tensorflow plotly scipy

Run:
  python app.py
"""

from flask import Flask, request, render_template, send_file
import os, re, warnings
import io
import pickle
import math
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from pandas.tseries.offsets import BDay
from scipy.interpolate import make_interp_spline
import plotly.graph_objects as go
import logging

warnings.filterwarnings('ignore')

# Reproducibility
np.random.seed(42)
import tensorflow as tf
tf.random.set_seed(42)

app = Flask(__name__)   
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MODEL_FOLDER'] = 'models'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['MODEL_FOLDER'], exist_ok=True)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# =========== Helpers ===========
# Ensure the allowed_file function correctly validates .xlsx files
ALLOWED_EXT = {'.csv', '.xlsx'}

def allowed_file(filename):
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXT


def clean_numeric(val):
    if isinstance(val, str):
        val = re.sub(r"[^\d.]", "", val)
    return float(val) if val != '' else np.nan


def create_dataset(data, look_back=1):
    X, y = [], []
    for i in range(len(data) - look_back - 1):
        X.append(data[i:(i + look_back), 0])
        y.append(data[i + look_back, 0])
    return np.array(X), np.array(y)


def save_results_automatically(results, stock_name):
    results_path = os.path.join('Hybrid_Model_Saham', f'{stock_name}_results.pkl')
    os.makedirs('Hybrid_Model_Saham', exist_ok=True)
    try:
        with open(results_path, 'wb') as f:
            pickle.dump(results, f)
        logging.info(f'Hasil prediksi untuk {stock_name} berhasil disimpan di {results_path}')
    except Exception as e:
        logging.error(f'Gagal menyimpan hasil prediksi untuk {stock_name}: {e}')


# Add a helper function to get stock names from the data_saham folder
def get_stock_names():
    data_folder = os.path.join(os.getcwd(), 'data_saham')
    if not os.path.exists(data_folder):
        return []
    return [os.path.splitext(file)[0] for file in os.listdir(data_folder) if file.endswith(('.csv', '.xlsx'))]

# Helper function to get uploaded files
def get_uploaded_files():
    upload_folder = app.config['UPLOAD_FOLDER']
    if not os.path.exists(upload_folder):
        return []
    return [os.path.splitext(file)[0] for file in os.listdir(upload_folder) if file.endswith(('.csv', '.xlsx'))]

# =========== Main route ===========
@app.route('/', methods=['GET', 'POST'])
def index():
    stock_names = get_uploaded_files()  # Fetch stock names dynamically

    if request.method == 'POST':
        stock_name = request.form.get('stock_name')
        if not stock_name:
            return '❌ Tidak ada saham yang dipilih.'

        # Construct file path based on stock name
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{stock_name}.xlsx")
        if not os.path.exists(file_path):
            return f'❌ File untuk saham {stock_name} tidak ditemukan.'

        # Read file
        try:
            df = pd.read_excel(file_path, skiprows=1)
        except Exception as e:
            return f'Error membaca file: {e}'

        logging.info(f"File {file_path} dibaca dengan sukses.")

        # normalize columns
        df.columns = ['date', 'open', 'high', 'low', 'close', 'adj_close', 'volume']
        df = df[~df['volume'].astype(str).str.contains('Dividend', na=False)]

        for col in ['open', 'high', 'low', 'close', 'adj_close', 'volume']:
            df[col] = df[col].apply(clean_numeric)
        df = df.dropna().reset_index(drop=True)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)

        # PARAMETERS
        look_back = 60
        epoch = int(request.form.get('epoch', 100))
        forecast_days = int(request.form.get('forecast_days', 60))
        # Keep forecast options fixed for UI: we'll produce 20/40/forecast_days

        # Prepare scaled series
        adj_close = df['adj_close'].values.reshape(-1, 1)
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(adj_close)

        X, y = create_dataset(scaled_data, look_back)
        if len(X) < 10:
            return 'Data terlalu sedikit untuk melatih model. Tambah data atau kurangi look_back.'

        train_size = int(len(X) * 0.8)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]

        X_train_lstm = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
        X_test_lstm = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

        # ARIMA on raw adj_close (train slice)
        train_data = df['adj_close'][:train_size]
        test_data = df['adj_close'][train_size:].reset_index(drop=True)

        arima_order = (3, 1, 2)
        arima_model = ARIMA(train_data, order=arima_order)
        arima_fit = arima_model.fit()
        pred_arima = arima_fit.forecast(steps=len(test_data)).reset_index(drop=True)

        # Residuals for LSTM
        residual = test_data.values - pred_arima.values
        scaler_lstm = MinMaxScaler()
        resid_scaled = scaler_lstm.fit_transform(residual.reshape(-1, 1))

        x_lstm, y_lstm = [], []
        for i in range(look_back, len(resid_scaled)):
            x_lstm.append(resid_scaled[i - look_back:i, 0])
            y_lstm.append(resid_scaled[i, 0])
        x_lstm, y_lstm = np.array(x_lstm), np.array(y_lstm)

        if len(x_lstm) == 0:
            return 'Tidak cukup residual untuk LSTM. Kurangi look_back atau tambah data.'

        x_lstm = x_lstm.reshape((x_lstm.shape[0], x_lstm.shape[1], 1))

        # Build LSTM
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(look_back, 1)),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        early_stop = EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)

        # Train LSTM on residuals
        model.fit(x_lstm, y_lstm, epochs=epoch, batch_size=16, verbose=0, callbacks=[early_stop], validation_split=0.1)

        # Predict residuals (test part)
        pred_resid_scaled = model.predict(x_lstm, verbose=0)
        pred_resid = scaler_lstm.inverse_transform(pred_resid_scaled).flatten()

        # Align ARIMA (skip first look_back to match residual predictions)
        pred_arima_aligned = pred_arima[look_back:]
        actual = test_data[look_back:]
        min_len = min(len(pred_arima_aligned), len(pred_resid))
        hybrid_pred = pred_arima_aligned[:min_len].values + pred_resid[:min_len]
        actual_vals = actual[:min_len].values

        # Evaluation
        mae = mean_absolute_error(actual_vals, hybrid_pred)
        mape = mean_absolute_percentage_error(actual_vals, hybrid_pred) * 100
        rmse = math.sqrt(np.mean((actual_vals - hybrid_pred) ** 2))
        try:
            r2 = float(r2_score(actual_vals, hybrid_pred))
        except Exception:
            r2 = None

        # ===== Overfitting detection (train-side)
        train_pred_arima = arima_fit.predict()
        train_resid = train_data.values - train_pred_arima.values
        # scale train resid with new scaler to avoid data leakage? we'll fit a fresh scaler
        scaler_lstm_train = MinMaxScaler()
        train_resid_scaled = scaler_lstm_train.fit_transform(train_resid.reshape(-1, 1))

        x_train_lstm, y_train_lstm = [], []
        for i in range(look_back, len(train_resid_scaled)):
            x_train_lstm.append(train_resid_scaled[i - look_back:i, 0])
            y_train_lstm.append(train_resid_scaled[i, 0])
        x_train_lstm, y_train_lstm = np.array(x_train_lstm), np.array(y_train_lstm)

        if len(x_train_lstm) > 0:
            x_train_lstm = x_train_lstm.reshape((x_train_lstm.shape[0], x_train_lstm.shape[1], 1))
            train_pred_resid_scaled = model.predict(x_train_lstm, verbose=0)
            train_pred_resid = scaler_lstm_train.inverse_transform(train_pred_resid_scaled).flatten()

            train_pred_hybrid = train_pred_arima[look_back:len(train_pred_resid)+look_back].values + train_pred_resid
            train_actual = train_data[look_back:len(train_pred_resid)+look_back].values

            mae_train = mean_absolute_error(train_actual, train_pred_hybrid)
            mape_train = mean_absolute_percentage_error(train_actual, train_pred_hybrid) * 100
        else:
            mae_train = float('nan')
            mape_train = float('nan')

        # Overfit ratio logic
        try:
            overfit_ratio = mae / mae_train if not math.isnan(mae_train) and mae_train != 0 else float('inf')
        except Exception:
            overfit_ratio = float('inf')

        if overfit_ratio > 1.5:
            overfit_status = '⚠️ Overfitting Detected'
            color_status = 'red'
        elif overfit_ratio < 0.5:
            overfit_status = '⚠️ Underfitting Detected'
            color_status = 'orange'
        else:
            overfit_status = '✅ Model Generalizes Well'
            color_status = 'green'

        # ===== Forecast forward (hybrid) with residual rolling
        # Fit ARIMA on full series
        arima_full = ARIMA(df['adj_close'], order=arima_order).fit()
        arima_future = arima_full.forecast(steps=forecast_days)

        # prepare last residual window
        if len(residual) < look_back:
            return 'Data residual terlalu pendek untuk forecasting. Tambah data atau kurangi look_back.'

        last_resid_window = residual[-look_back:]
        last_resid_window_scaled = scaler_lstm.transform(last_resid_window.reshape(-1, 1)).flatten().tolist()

        future_resid_scaled = []
        window = last_resid_window_scaled.copy()
        for i in range(forecast_days):
            x_in = np.array(window[-look_back:]).reshape(1, look_back, 1)
            yhat = model.predict(x_in, verbose=0)
            yhat_val = float(yhat[0, 0])
            future_resid_scaled.append(yhat_val)
            window.append(yhat_val)

        future_resid = scaler_lstm.inverse_transform(np.array(future_resid_scaled).reshape(-1, 1)).flatten()
        arima_future_vals = np.array(arima_future)
        hybrid_future_raw = arima_future_vals + future_resid

        # ===== Add realistic volatility and cap daily moves
        recent_returns = df['adj_close'].pct_change().dropna().iloc[-60:]
        historical_volatility = recent_returns.std() if len(recent_returns) > 0 else 0.01
        historical_mean_return = recent_returns.mean() if len(recent_returns) > 0 else 0.0

        last_price = df['adj_close'].iloc[-1]
        transition_factor = np.linspace(0, 1, forecast_days)

        np.random.seed(42)
        dt = 1
        drift = historical_mean_return
        volatility = historical_volatility * 0.7

        price_path = [last_price]
        for i in range(forecast_days):
            arima_trend = hybrid_future_raw[i] - (price_path[-1] if i == 0 else hybrid_future_raw[i-1])
            shock = np.random.normal(drift * dt, volatility * math.sqrt(dt))
            weight_arima = 0.7 * (1 - transition_factor[i] * 0.3)
            weight_random = 1 - weight_arima
            next_price = price_path[-1] * (1 + weight_arima * (arima_trend / price_path[-1]) + weight_random * shock)
            max_change = price_path[-1] * 0.03
            if next_price > price_path[-1] + max_change:
                next_price = price_path[-1] + max_change
            elif next_price < price_path[-1] - max_change:
                next_price = price_path[-1] - max_change
            price_path.append(next_price)

        hybrid_future = np.array(price_path[1:])

        # Generate business dates
        last_date = df['date'].iloc[-1]
        future_dates = pd.bdate_range(start=last_date + BDay(1), periods=forecast_days)

       
        # ===== Create interactive charts for 20/40/forecast_days
        def make_chart(days, title):
            # pick the hybrid_future segment
            days = int(days)
            raw = hybrid_future[:days]
            # smoothing
            x_fore = np.arange(len(raw))
            if len(raw) >= 4:
                x_smooth = np.linspace(0, len(raw) - 1, len(raw) * 3)
                spl = make_interp_spline(x_fore, raw, k=3)
                smooth_vals = spl(x_smooth)
                smooth_dates = [future_dates[0] + BDay(int(d)) for d in np.linspace(0, len(future_dates) - 1, len(smooth_vals))]
            else:
                smooth_vals = raw
                smooth_dates = list(future_dates[:len(raw)])

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df['date'], y=df['adj_close'], mode='lines', name='Historical'))
            # connector
            if len(smooth_vals) > 0:
                connector_x = [df['date'].iloc[-1], smooth_dates[0]]
                connector_y = [df['adj_close'].iloc[-1], smooth_vals[0]]
                fig.add_trace(go.Scatter(x=connector_x, y=connector_y, mode='lines', line=dict(color='orange'), showlegend=False))
                pred_x = [df['date'].iloc[-1]] + smooth_dates
                pred_y = [df['adj_close'].iloc[-1]] + list(smooth_vals)
                fig.add_trace(go.Scatter(x=pred_x, y=pred_y, mode='lines', name=f'Forecast {days}D', line=dict(color='orange', width=3)))

                # bounds
                upper = smooth_vals * 1.05
                lower = smooth_vals * 0.95
                fig.add_trace(go.Scatter(x=smooth_dates, y=upper, mode='lines', line=dict(dash='dash'), name='Upper'))
                fig.add_trace(go.Scatter(x=smooth_dates, y=lower, mode='lines', fill='tonexty', name='Lower'))

            fig.update_layout(title=title, template='plotly_white', height=480)
            fig.update_xaxes(type='date')
            return fig.to_html(full_html=False)

        graph_20_html = make_chart(20, 'Forecast 20 Days (Hybrid ARIMA-LSTM)')
        graph_40_html = make_chart(40, 'Forecast 40 Days (Hybrid ARIMA-LSTM)')
        graph_60_html = make_chart(forecast_days, f'Forecast {forecast_days} Days (Hybrid ARIMA-LSTM)')

        stats = {
            'mae': f"{mae:.2f}",
            'mape': f"{mape:.4f}%",
            'r2': f"{r2:.4f}" if r2 is not None else 'N/A',
            'starting_price': f"{hybrid_future[0]:,.2f}",
            'ending_price': f"{hybrid_future[-1]:,.2f}",
            'total_change': f"{hybrid_future[-1] - hybrid_future[0]:,.2f}",
            'rmse': f"{rmse:.2f}"
        }

        # Define results dictionary
        results = {
            'charts': {
                '20': graph_20_html,
                '40': graph_40_html,
                '60': graph_60_html
            },
            'stats': stats
        }

        # Automatically save results
        save_results_automatically(results, stock_name)

        # RENDER TEMPLATE: results.html dengan data yang dibutuhkan
        return render_template('results.html', 
                             stats=stats, 
                             graph_20_html=graph_20_html, 
                             graph_40_html=graph_40_html, 
                             graph_60_html=graph_60_html)

    # Render the template with dynamic stock names
    return render_template('index.html', stock_names=stock_names)


@app.route('/load_results/<stock_name>', methods=['GET'])
def load_results(stock_name):
    save_path = os.path.join('Hybrid_Model_Saham', f'{stock_name}_results.pkl')
    try:
        with open(save_path, 'rb') as f:
            results = pickle.load(f)
        return render_template('results.html', 
                               stats=results['stats'], 
                               graph_20_html=results['graph_20_html'], 
                               graph_40_html=results['graph_40_html'], 
                               graph_60_html=results['graph_60_html'])
    except Exception as e:
        return f'❌ Gagal memuat hasil prediksi untuk {stock_name}: {e}'


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)