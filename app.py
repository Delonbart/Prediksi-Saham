from flask import Flask, request, render_template
import os, re, warnings
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from pandas.tseries.offsets import BDay
from scipy.interpolate import make_interp_spline
import plotly.graph_objects as go

warnings.filterwarnings("ignore")

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# === Fungsi bantu ===
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ['csv', 'xls', 'xlsx']

def clean_numeric(val):
    if isinstance(val, str):
        val = re.sub(r'[^\d.]', '', val)
    return float(val) if val != '' else np.nan

# === Route utama ===
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files['file']
        if not file or not allowed_file(file.filename):
            return "❌ Format file tidak didukung. Gunakan .csv atau .xlsx."

        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(file_path)

        # === 1. Baca file Excel / CSV ===
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path, skiprows=1)

        df.columns = ['date', 'open', 'high', 'low', 'close', 'adj_close', 'volume']
        df = df[~df['volume'].astype(str).str.contains('Dividend', na=False)]

        for col in ['open', 'high', 'low', 'close', 'adj_close', 'volume']:
            df[col] = df[col].apply(clean_numeric)
        df = df.dropna().reset_index(drop=True)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')

        # === 2. Siapkan data ===
        adj_close = df['adj_close'].values.reshape(-1, 1)
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(adj_close)
        look_back = 60

        def create_dataset(data, look_back=1):
            X, y = [], []
            for i in range(len(data) - look_back - 1):
                X.append(data[i:(i + look_back), 0])
                y.append(data[i + look_back, 0])
            return np.array(X), np.array(y)

        X, y = create_dataset(scaled_data, look_back)
        train_size = int(len(X) * 0.8)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]

        # === 3. ARIMA ===
        train_data = df['adj_close'][:train_size]
        test_data = df['adj_close'][train_size:].reset_index(drop=True)
        arima_model = ARIMA(train_data, order=(3, 1, 2))
        arima_fit = arima_model.fit()
        pred_arima = arima_fit.forecast(steps=len(test_data)).reset_index(drop=True)

        # === 4. LSTM Residual ===
        residual = test_data.values - pred_arima.values
        scaler_lstm = MinMaxScaler()
        resid_scaled = scaler_lstm.fit_transform(residual.reshape(-1, 1))

        x_lstm, y_lstm = [], []
        for i in range(look_back, len(resid_scaled)):
            x_lstm.append(resid_scaled[i - look_back:i, 0])
            y_lstm.append(resid_scaled[i, 0])
        x_lstm, y_lstm = np.array(x_lstm), np.array(y_lstm)
        x_lstm = x_lstm.reshape((x_lstm.shape[0], x_lstm.shape[1], 1))

        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(look_back, 1)),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        early_stop = EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)

        epoch = int(request.form.get('epoch', 100))
        model.fit(x_lstm, y_lstm, epochs=epoch, batch_size=16, verbose=0, callbacks=[early_stop])

        pred_resid_scaled = model.predict(x_lstm, verbose=0)
        pred_resid = scaler_lstm.inverse_transform(pred_resid_scaled).flatten()

        # === 5. Hybrid Combine ===
        pred_arima_aligned = pred_arima[look_back:]
        actual = test_data[look_back:]
        min_len = min(len(pred_arima_aligned), len(pred_resid))
        hybrid_pred = pred_arima_aligned[:min_len].values + pred_resid[:min_len]
        actual = actual[:min_len].values

        mae = mean_absolute_error(actual, hybrid_pred)
        mape = mean_absolute_percentage_error(actual, hybrid_pred) * 100
        rmse = np.sqrt(np.mean((actual - hybrid_pred) ** 2))
        try:
            r2 = float(r2_score(actual, hybrid_pred))
        except Exception:
            r2 = None


        # === 6. Forecast & Chart untuk 20, 40, 60 hari ===
        def make_forecast_and_chart(forecast_days, title, residual, look_back, scaler_lstm, model, df):
            arima_full = ARIMA(df['adj_close'], order=(3, 1, 2)).fit()
            arima_future = arima_full.forecast(steps=forecast_days)
            last_resid_window = np.array(residual)[-look_back:]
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
            hybrid_future_raw = arima_future.values + future_resid
            future_dates = pd.bdate_range(start=df['date'].iloc[-1] + BDay(1), periods=forecast_days)
            # Smoothing
            x_fore = np.arange(len(hybrid_future_raw))
            x_smooth = np.linspace(0, len(hybrid_future_raw) - 1, len(hybrid_future_raw) * 3)
            spl = make_interp_spline(x_fore, hybrid_future_raw, k=3)
            hybrid_smooth = spl(x_smooth)
            smooth_dates = [future_dates[0] + BDay(int(d)) for d in np.linspace(0, len(future_dates) - 1, len(hybrid_smooth))]
            # Chart
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df['date'], y=df['adj_close'],
                mode='lines',
                line=dict(color='royalblue', width=2),
                name='Historical'
            ))
            fig.add_trace(go.Scatter(
                x=smooth_dates,
                y=hybrid_smooth,
                mode='lines',
                line=dict(color='orange', width=3, shape='spline', smoothing=1.3),
                name=f'Forecast {forecast_days}D (Hybrid)'
            ))
            upper_bound = hybrid_smooth * 1.05
            lower_bound = hybrid_smooth * 0.95
            fig.add_trace(go.Scatter(
                x=smooth_dates, y=upper_bound,
                mode='lines', line=dict(width=0),
                showlegend=False
            ))
            fig.add_trace(go.Scatter(
                x=smooth_dates, y=lower_bound,
                mode='lines', line=dict(width=0),
                fill='tonexty', fillcolor='rgba(255,165,0,0.2)',
                name='Confidence Interval'
            ))
            fig.update_layout(
                title=title,
                xaxis_title="Tanggal",
                yaxis_title="Harga Saham",
                template='plotly_white',
                height=550
            )
            fig.update_xaxes(type='date')
            return fig.to_html(full_html=False), hybrid_smooth

        graph_20_html, _ = make_forecast_and_chart(20, "📈 Forecast 20 Hari (Hybrid ARIMA-LSTM)", residual, look_back, scaler_lstm, model, df)
        graph_40_html, _ = make_forecast_and_chart(40, "📈 Forecast 40 Hari (Hybrid ARIMA-LSTM)", residual, look_back, scaler_lstm, model, df)
        graph_60_html, hybrid_smooth_60 = make_forecast_and_chart(60, "📈 Forecast 60 Hari (Hybrid ARIMA-LSTM)", residual, look_back, scaler_lstm, model, df)

        # === 9. Statistik hasil (ambil dari prediksi 60 hari) ===
        stats = {
            'mae': f"{mae:.2f}",
            'mape': f"{mape:.4f}%",
            'r2': f"{r2:.4f}" if r2 is not None else 'N/A',
            'starting_price': f"{hybrid_smooth_60[0]:,.2f}",
            'ending_price': f"{hybrid_smooth_60[-1]:,.2f}",
            'total_change': f"{hybrid_smooth_60[-1] - hybrid_smooth_60[0]:,.2f}",
            'rmse': f"{rmse:.2f}"
        }

        if os.path.exists(file_path):
            os.remove(file_path)
        return render_template(
            'results.html',
            stats=stats,
            graph_20_html=graph_20_html,
            graph_40_html=graph_40_html,
            graph_60_html=graph_60_html
        )

    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=True)
