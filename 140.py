# ============================================================
# FINAL Seismic Minute-MEAN Bot (Gap-aware, Auto-Refill)
# - IRIS waveform is 1-second sampling (or higher)
# - Minute value = mean(|amp|) among samples inside that minute
# - Forecast commands: /forecast_5m /forecast_15m /forecast_30m /forecast_1h
# - 3 models: Ridge + HistGB + Physics-Informed GRU (Keras)
# - Auto true-future validation after horizon (asyncio.sleep)
# - Auto-refill DB on every forecast (12h; fallback to 24h if too few points)
# - Gap-aware minimum-data check (robust to missing minutes)
# + Naive baseline added (persistence): ŷ(t+h)=y(t)
# ============================================================

import os
import io
import asyncio
import numpy as np
import pandas as pd
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datetime import timedelta
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, InputFile
from telegram.ext import Application, CommandHandler, ContextTypes, CallbackQueryHandler

from obspy.clients.fdsn import Client
from obspy import UTCDateTime

from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
import warnings
warnings.simplefilter("ignore", ConvergenceWarning)

# ---- TensorFlow / Keras ----
TF_AVAILABLE = True
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except Exception:
    TF_AVAILABLE = False

# ---------------------------
# LOGGING
# ---------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("seismic_bot")

# ---------------------------
# CONFIG
# ---------------------------
BOT_TOKEN = os.getenv("SEISMIC_BOT_TOKEN") or "7273471906:AAFKrRlhOXKJNUDjUhIHnbZXj3MtgIaoP4s"

client = Client("IRIS")
network, station, location, channel = "QZ", "CHM", "20", "HNZ"

HISTORY_KEEP_DAYS = 7
TRAIN_MINUTES = 12 * 60
PLOT_PAST_MINUTES = 360
MODEL_WINDOW_MINUTES = 60

MAX_ENERGY_GROWTH = 1.25
GAP_TOLERANCE = 0.70
MIN_WINDOWS = 10

# Adaptive PI switch parameters (for minute-mean scale)
# (Mean is typically much smaller than max, so threshold must be lower)
PI_SWITCH_THRESHOLD = 80.0
PI_SWITCH_K = 20.0

# ---------------------------
# In-memory DB
# ---------------------------
db = pd.DataFrame(columns=["time", "amp_mean", "energy"])
db.set_index("time", inplace=True)

FORECASTS = []

# ---------------------------
# Data acquisition
# ---------------------------
def fetch_waveform(start_time: UTCDateTime, end_time: UTCDateTime):
    st = client.get_waveforms(
        network=network, station=station, location=location, channel=channel,
        starttime=start_time, endtime=end_time
    )
    st.detrend("linear")
    st.filter("bandpass", freqmin=1.0, freqmax=10.0)
    return st[0]

def aggregate_to_1min_mean(tr):
    """
    IRIS waveform >=1Hz -> minute value = mean(|amp|) inside that minute.
    """
    tr = tr.copy()
    sr = float(tr.stats.sampling_rate)
    data = tr.data.astype(float)
    t0 = float(tr.stats.starttime.timestamp)

    times = t0 + np.arange(len(data)) / sr
    minute_bin = (np.floor(times / 60.0) * 60.0).astype(np.int64)

    df = pd.DataFrame({"m": minute_bin, "abs": np.abs(data)})
    g = df.groupby("m", sort=True)

    amp_mean = g["abs"].mean().values
    energy = amp_mean ** 2

    m_index = g.size().index.values
    dt_index = pd.to_datetime(m_index, unit="s", utc=True).tz_convert(None)
    return dt_index, {"amp_mean": amp_mean, "energy": energy}

def rebuild_db_from_trace(dt_index, feats):
    """
    Build DB fully from fetched rolling window.
    Also makes minute index contiguous and fills short gaps.
    """
    global db
    idx = pd.to_datetime(dt_index).tz_localize(None)

    db_full = pd.DataFrame(feats, index=idx)
    db_full = db_full[~db_full.index.duplicated(keep="last")]
    db_full.sort_index(inplace=True)

    cutoff = pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(days=HISTORY_KEEP_DAYS)
    db_full = db_full[db_full.index >= cutoff]

    if not db_full.empty:
        full_idx = pd.date_range(db_full.index.min(), db_full.index.max(), freq="1min")
        db_full = db_full.reindex(full_idx)
        db_full["amp_mean"] = db_full["amp_mean"].interpolate(limit_direction="both")
        db_full["energy"] = (db_full["amp_mean"].values ** 2)

    db = db_full  # important

# ---------------------------
# Plot helpers
# ---------------------------
def create_plot_minute_series(dt_index, values, title="Minute mean |amp|"):
    plt.figure(figsize=(10, 4))
    plt.plot(pd.to_datetime(dt_index).to_pydatetime(), values, label="minute mean(|amp|)")
    plt.title(title)
    plt.xlabel("UTC time")
    plt.ylabel("Mean |amp| per minute")
    plt.grid(True)
    plt.legend()
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png")
    plt.close()
    buf.seek(0)
    return buf

def create_overlay_plot_4(actual_times, actual_vals, f_times, p_ridge, p_hgb, p_gru, p_naive, title):
    plt.figure(figsize=(12, 5))
    plt.plot(actual_times, actual_vals, label="Actual (minute mean)")
    plt.plot(f_times, p_naive, label="Naive (persistence)", linestyle=":")
    plt.plot(f_times, p_ridge, label="Ridge", linestyle="--")
    plt.plot(f_times, p_hgb, label="HistGB", linestyle="--")
    plt.plot(f_times, p_gru, label="PI-GRU", linestyle="--")
    plt.title(title)
    plt.xlabel("UTC time")
    plt.ylabel("Minute mean(|amp|)")
    plt.grid(True)
    plt.legend()
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png")
    plt.close()
    buf.seek(0)
    return buf

# ---------------------------
# Telegram safe reply
# ---------------------------
async def reply_photo_any(update: Update, photo_buf, caption: str):
    if update.callback_query:
        await update.callback_query.message.reply_photo(photo=InputFile(photo_buf), caption=caption)
    else:
        await update.message.reply_photo(photo=InputFile(photo_buf), caption=caption)

async def reply_text_any(update: Update, text: str):
    if update.callback_query:
        await update.callback_query.message.reply_text(text)
    else:
        await update.message.reply_text(text)

# ---------------------------
# /start + buttons
# ---------------------------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    keyboard = [
        [InlineKeyboardButton("Mean 1m", callback_data='m1m')],
        [InlineKeyboardButton("Mean 15m", callback_data='m15m')],
        [InlineKeyboardButton("Mean 1h", callback_data='m1h')],
        [InlineKeyboardButton("Mean 3h", callback_data='m3h')],
        [InlineKeyboardButton("Mean 6h", callback_data='m6h')],
        [InlineKeyboardButton("Mean 1d", callback_data='m1d')],
        [InlineKeyboardButton("Mean 1w", callback_data='m1w')],
    ]
    await update.message.reply_text(
        "🌋 Welcome!\n"
        "Forecast commands:\n"
        "/forecast_5m /forecast_15m /forecast_30m /forecast_1h\n\n"
        "Buttons show minute-mean series (mean(|amp|) per minute):",
        reply_markup=InlineKeyboardMarkup(keyboard)
    )

async def send_mean(update: Update, context: ContextTypes.DEFAULT_TYPE, seconds: int):
    end_time = UTCDateTime() - 600
    start_time = end_time - seconds

    try:
        tr = fetch_waveform(start_time, end_time)
        dt_index, feats = aggregate_to_1min_mean(tr)
    except Exception as e:
        await reply_text_any(update, f"❌ Error fetching data: {e}")
        return

    val = float(np.max(feats["amp_mean"])) if len(feats["amp_mean"]) else 0.0
    caption = (
        f"📈 Minute-mean amplitude (max shown): {val:.3f}\n"
        f"🕒 Period: {start_time.isoformat()} to {end_time.isoformat()} UTC\n"
        f"🧾 Each point = mean(|amp|) in that minute"
    )
    buf = create_plot_minute_series(dt_index, feats["amp_mean"], title=f"Minute mean(|amp|) (last {seconds//60} min)")
    await reply_photo_any(update, buf, caption)

async def button_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()

    duration_map = {
        'm1m': 1 * 60,
        'm15m': 15 * 60,
        'm1h': 60 * 60,
        'm3h': 3 * 60 * 60,
        'm6h': 6 * 60 * 60,
        'm1d': 24 * 60 * 60,
        'm1w': 7 * 24 * 60 * 60
    }
    seconds = duration_map.get(query.data)
    if seconds:
        await send_mean(update, context, seconds)

# ---------------------------
# Forecast utilities
# ---------------------------
def make_supervised_multi(series: np.ndarray, W: int, H: int):
    series = np.asarray(series, dtype=float)
    T = len(series)
    N = T - W - H + 1
    if N <= 0:
        return np.empty((0, W)), np.empty((0, H))
    X = np.zeros((N, W), dtype=float)
    Y = np.zeros((N, H), dtype=float)
    for i in range(N):
        X[i] = series[i:i+W]
        Y[i] = series[i+W:i+W+H]
    return X, Y

def add_rolling_features(x_window: np.ndarray):
    w = np.asarray(x_window, dtype=float)
    feats = [
        w[-1],
        np.mean(w[-5:]),  np.std(w[-5:]),
        np.mean(w[-15:]), np.std(w[-15:]),
        np.mean(w),       np.std(w),
        np.max(w[-15:]),  np.max(w),
        np.min(w[-15:]),  np.min(w),
    ]
    return np.asarray(feats, dtype=float)

def make_tree_features(X: np.ndarray):
    return np.vstack([add_rolling_features(x) for x in X])

def clip_nonneg(preds):
    preds = np.asarray(preds, dtype=float)
    preds[preds < 0] = 0.0
    return preds

# ---------------------------
# ✅ Naive baseline (Persistence)
# ---------------------------
def compute_naive_persistence(series_raw: np.ndarray, H: int):
    """
    Predicts the next H values as the last observed value.
    y_hat(t+h) = y(t)
    """
    last_val = float(series_raw[-1])
    return np.repeat(last_val, H).astype(float)

# Ridge
def train_ridge_multi(X, Y, alpha=1.0):
    m = Ridge(alpha=alpha)
    m.fit(X, Y)
    return m

def predict_ridge_multi(model, x_last):
    return model.predict(x_last.reshape(1, -1))[0]

# HistGB
def train_hgb_multi(F, Y):
    H = Y.shape[1]
    models = []
    for k in range(H):
        m = HistGradientBoostingRegressor(
            max_depth=6,
            learning_rate=0.05,
            max_iter=300,
            random_state=42
        )
        m.fit(F, Y[:, k])
        models.append(m)
    return models

def predict_hgb_multi(models, f_last):
    return np.array([m.predict(f_last.reshape(1, -1))[0] for m in models], dtype=float)

# ---------------------------
# PI-GRU log1p + adaptive physics (output linear)
# ---------------------------
def build_gru_model_log(W: int, H: int):
    inp = keras.Input(shape=(W, 1))
    x = layers.GRU(64, return_sequences=False)(inp)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(H, activation=None)(x)  # linear output
    return keras.Model(inp, out)

def set_pi_loss_with_scaler(mean_, scale_,
                            lambda_s=0.02, lambda_e=0.01, growth=1.25,
                            thr=80.0, k=20.0):
    mean_ = float(mean_)
    scale_ = float(scale_)

    def loss(y_true_packed, y_pred_log_scaled):
        y_true_log_scaled = y_true_packed[:, :-1]
        base_log_scaled = y_true_packed[:, -1]

        data = tf.reduce_mean(tf.keras.losses.huber(y_true_log_scaled, y_pred_log_scaled, delta=0.5))

        diff = y_pred_log_scaled[:, 1:] - y_pred_log_scaled[:, :-1]
        smooth = tf.reduce_mean(tf.square(diff))

        y_pred_log = y_pred_log_scaled * scale_ + mean_
        base_log = base_log_scaled * scale_ + mean_

        pred_raw = tf.math.expm1(y_pred_log)
        base_raw = tf.math.expm1(base_log)

        w = tf.sigmoid((thr - base_raw) / k)
        w = tf.clip_by_value(w, 0.0, 1.0)

        base_raw = tf.maximum(base_raw, 1e-3)
        base_energy = tf.square(base_raw) + 1e-8
        pred_energy = tf.square(pred_raw)
        ratio = pred_energy / base_energy[:, None]
        excess = tf.nn.relu(ratio - growth)
        energy_pen = tf.reduce_mean(tf.square(excess))

        return data + lambda_s * smooth + w * (lambda_e * energy_pen)

    return loss

def train_gru_pi_log_scaled(series_raw: np.ndarray, W: int, H: int,
                            epochs=50, batch_size=64):
    series_log = np.log1p(series_raw.astype(float))

    scaler = StandardScaler()
    series_s = scaler.fit_transform(series_log.reshape(-1, 1)).ravel()

    X, Y = make_supervised_multi(series_s, W=W, H=H)
    if len(X) < MIN_WINDOWS:
        return None, None

    base_log_scaled = X[:, -1]
    Y_packed = np.concatenate([Y, base_log_scaled.reshape(-1, 1)], axis=1).astype("float32")
    Xr = X.reshape(-1, W, 1).astype("float32")

    model = build_gru_model_log(W, H)
    loss = set_pi_loss_with_scaler(
        mean_=scaler.mean_[0],
        scale_=scaler.scale_[0],
        lambda_s=0.02, lambda_e=0.01,
        growth=MAX_ENERGY_GROWTH,
        thr=PI_SWITCH_THRESHOLD,
        k=PI_SWITCH_K
    )
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=loss)

    cb = keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)
    model.fit(Xr, Y_packed, epochs=epochs, batch_size=batch_size,
              verbose=0, validation_split=0.1, callbacks=[cb])

    return model, scaler

def predict_gru_pi_log_scaled(model, scaler: StandardScaler, series_raw: np.ndarray, W: int):
    series_log = np.log1p(series_raw.astype(float))
    series_s = scaler.transform(series_log.reshape(-1, 1)).ravel()
    x_last = series_s[-W:]
    xr = x_last.reshape(1, W, 1).astype("float32")

    pred_log_scaled = model.predict(xr, verbose=0)[0]
    pred_log = pred_log_scaled * scaler.scale_[0] + scaler.mean_[0]
    pred_raw = np.expm1(pred_log)
    pred_raw = np.clip(pred_raw, 0, None)
    return pred_raw

# ---------------------------
# Metrics: MAE + sMAPE (stable)
# ---------------------------
def compute_metrics(actual, pred):
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)

    mae = float(np.mean(np.abs(actual - pred)))
    denom = (np.abs(actual) + np.abs(pred) + 1e-8)
    smape = float(np.mean(2.0 * np.abs(pred - actual) / denom) * 100.0)
    return mae, smape

# ---------------------------
# Validation (auto)
# ---------------------------
async def validate_3model_nojob(context: ContextTypes.DEFAULT_TYPE, chat_id: int, fc: dict):
    f_times = fc["times"]
    preds = fc["preds"]
    H = int(fc["horizon_m"])

    start_dt = pd.Timestamp(f_times[0])
    end_dt = pd.Timestamp(f_times[-1]) + pd.Timedelta(minutes=1)

    try:
        tr = fetch_waveform(UTCDateTime(start_dt.to_pydatetime()),
                            UTCDateTime(end_dt.to_pydatetime()))
        dt_index, feats = aggregate_to_1min_mean(tr)

        actual_series = pd.Series(feats["amp_mean"], index=dt_index)
        idx = pd.to_datetime(f_times)
        actual_series = actual_series.reindex(idx).interpolate(limit_direction="both")

        actual_vals = np.asarray(actual_series.values, dtype=float)
        if np.isnan(actual_vals).any() or len(actual_vals) != H:
            await context.bot.send_message(chat_id=chat_id, text="⚠️ Validation failed: missing actual minute values.")
            return

        lines = [
            f"✅ True-future validation finished (h={H} min)",
            f"Base UTC: {pd.Timestamp(fc['base_time']).isoformat()}",
        ]
        # Print Naive first (baseline)
        for name in ["Naive", "Ridge", "HistGB", "PI-GRU"]:
            pred = preds.get(name)
            if pred is None:
                continue
            mae, smape = compute_metrics(actual_vals, pred)
            lines.append(f"- {name}: MAE={mae:.4f} | sMAPE={smape:.2f}%")

        buf = create_overlay_plot_4(
            actual_series.index.to_pydatetime(), actual_vals,
            f_times,
            preds["Ridge"], preds["HistGB"], preds["PI-GRU"], preds["Naive"],
            title=f"Validation: Actual vs 4 preds (h={H} min)"
        )
        await context.bot.send_photo(chat_id=chat_id, photo=InputFile(buf), caption="\n".join(lines))

    except Exception as e:
        await context.bot.send_message(chat_id=chat_id, text=f"❌ Validation error: {e}")

# ---------------------------
# Forecast command (3 models + Naive)
# ---------------------------
async def cmd_forecast(update: Update, context: ContextTypes.DEFAULT_TYPE, horizon_minutes: int):
    if not TF_AVAILABLE:
        await reply_text_any(update, "❌ TensorFlow/Keras not installed. Run: python -m pip install tensorflow")
        return

    H = int(horizon_minutes)
    W = int(MODEL_WINDOW_MINUTES)

    # 1) Fetch rolling TRAIN_MINUTES (12h). If too few points, auto-try 24h.
    end_time = UTCDateTime() - 600
    start_time = end_time - (TRAIN_MINUTES * 60)

    try:
        tr = fetch_waveform(start_time, end_time)
        dt_index, feats = aggregate_to_1min_mean(tr)
        rebuild_db_from_trace(dt_index, feats)
    except Exception as e:
        await reply_text_any(update, f"❌ Error fetching waveform: {e}")
        return

    # If IRIS gives too few minutes, try 24h once
    if len(db) < 120:
        try:
            tr2 = fetch_waveform(end_time - 24 * 60 * 60, end_time)
            dt2, feats2 = aggregate_to_1min_mean(tr2)
            rebuild_db_from_trace(dt2, feats2)
        except Exception:
            pass

    if db.empty or "amp_mean" not in db.columns:
        await reply_text_any(update, "⚠️ No usable minute data returned from IRIS for this station/time.")
        return

    series_raw = db["amp_mean"].values.astype(float)

    # Gap-aware minimum data requirement
    min_needed = int(GAP_TOLERANCE * W) + H
    if len(series_raw) < min_needed:
        await reply_text_any(update, f"⚠️ Not enough minute data ({len(series_raw)}/{min_needed}). IRIS availability gap.")
        return

    X, Y = make_supervised_multi(series_raw, W=W, H=H)
    if len(X) < MIN_WINDOWS:
        await reply_text_any(update, f"⚠️ Not enough training windows ({len(X)}/{MIN_WINDOWS}).")
        return

    # Train Ridge + HistGB (unchanged structure)
    try:
        ridge = train_ridge_multi(X, Y, alpha=1.0)
        F = make_tree_features(X)
        hgb_models = train_hgb_multi(F, Y)
    except Exception as e:
        await reply_text_any(update, f"❌ Ridge/HistGB training error: {e}")
        return

    # Train PI-GRU (safe)
    gru, scaler = train_gru_pi_log_scaled(series_raw, W=W, H=H, epochs=50, batch_size=64)

    # Predict
    try:
        x_last_raw = series_raw[-W:]

        # ✅ Naive baseline
        p_naive = compute_naive_persistence(series_raw, H)

        p_ridge = clip_nonneg(predict_ridge_multi(ridge, x_last_raw))
        f_last = add_rolling_features(x_last_raw)
        p_hgb = clip_nonneg(predict_hgb_multi(hgb_models, f_last))

        if gru is None or scaler is None:
            p_gru = p_hgb.copy()
            await reply_text_any(update, "⚠️ PI-GRU skipped (insufficient windows). Using HistGB as fallback.")
        else:
            p_gru = predict_gru_pi_log_scaled(gru, scaler, series_raw, W=W)

    except Exception as e:
        await reply_text_any(update, f"❌ Prediction error: {e}")
        return

    base_time = db.index.max()
    f_times = [base_time + timedelta(minutes=i + 1) for i in range(H)]

    # Plot
    hist_start = base_time - pd.Timedelta(minutes=PLOT_PAST_MINUTES)
    actual_df = db[db.index >= hist_start]
    actual_times = list(actual_df.index.to_pydatetime())
    actual_vals = actual_df["amp_mean"].values

    buf = create_overlay_plot_4(
        actual_times, actual_vals,
        f_times, p_ridge, p_hgb, p_gru, p_naive,
        title=f"4-model forecast next {H} min (minute mean)"
    )
    caption = (
        f"🔮 4-model forecast next {H} min\n"
        f"Target: minute mean(|amp|)\n"
        f"W={W} | train={TRAIN_MINUTES}min | PI-GRU: log1p + adaptive physics\n"
        f"Baseline: Naive persistence\n"
        f"PI thr={PI_SWITCH_THRESHOLD} k={PI_SWITCH_K} growth={MAX_ENERGY_GROWTH}\n"
        f"Base UTC: {base_time.isoformat()}\n"
        f"⏳ Auto-validation will arrive after {H} min."
    )
    await reply_photo_any(update, buf, caption)

    # Schedule validation
    fc_obj = {
        "base_time": base_time,
        "horizon_m": H,
        "times": f_times,
        "preds": {
            "Naive": p_naive,
            "Ridge": p_ridge,
            "HistGB": p_hgb,
            "PI-GRU": p_gru
        }
    }
    FORECASTS.append(fc_obj)

    async def delayed_validate():
        await asyncio.sleep(H * 60 + 10)
        await validate_3model_nojob(context, update.effective_chat.id, fc_obj)

    asyncio.create_task(delayed_validate())

# ---------------------------
# Forecast wrappers
# ---------------------------
async def forecast_5m(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await cmd_forecast(update, context, 5)

async def forecast_15m(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await cmd_forecast(update, context, 15)

async def forecast_30m(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await cmd_forecast(update, context, 30)

async def forecast_1h(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await cmd_forecast(update, context, 60)

# ---------------------------
# MAIN
# ---------------------------
if __name__ == "__main__":
    app = Application.builder().token(BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CallbackQueryHandler(button_handler))

    app.add_handler(CommandHandler("forecast_5m", forecast_5m))
    app.add_handler(CommandHandler("forecast_15m", forecast_15m))
    app.add_handler(CommandHandler("forecast_30m", forecast_30m))
    app.add_handler(CommandHandler("forecast_1h", forecast_1h))

    print("✅ Seismic bot is running...")
    app.run_polling()