"""
HFT Auto Trading Bot — KuCoin Futures Edition (Dynamic ATR TP/SL + Dynamic Max Leverage)
========================================================================================
Updates:
  1. Dynamic ATR-based TP & SL (adapts to current 1m volatility instead of fixed %)
  2. Dynamic Leverage sizing tied to ATR stop distance (uses up to MAX_ALLOWED_LEVERAGE
     when volatility is tight, scales down automatically when ATR widens)
  3. Fast first-move exit: exits immediately on ATR TP, ATR SL, or fast pullback after
     the first favorable price tick clears round-trip fees
  4. Retains inverted/contrarian signal logic, capped FFT, and orderbook imbalance
"""

# ═══════════════════════════════════════════════════════════════════════════════
# IMPORTS
# ═══════════════════════════════════════════════════════════════════════════════

import time
import hmac
import json
import base64
import hashlib
import datetime
import os
import requests
import numpy as np
import talib
import gc
from scipy.fft import fft, fftfreq

# ═══════════════════════════════════════════════════════════════════════════════
# FILE SETUP
# ═══════════════════════════════════════════════════════════════════════════════

TRADE_STATE_FILE = "trade_state.json"
TRADES_LOG_FILE = "trades.txt"
ANALYTICS_FILE = "analytics.json"


def clean_trades_file():
    try:
        with open(TRADES_LOG_FILE, "w", encoding="utf-8") as f:
            f.write("")
        print(f"  [file] {TRADES_LOG_FILE} cleaned/created")
    except Exception as e:
        print(f"  [file] error cleaning {TRADES_LOG_FILE}: {e}")


_cleaned = []
for _f in [TRADE_STATE_FILE, ANALYTICS_FILE]:
    try:
        if os.path.exists(_f):
            os.remove(_f)
            _cleaned.append(_f)
    except Exception:
        pass
del _f
gc.collect()

clean_trades_file()

print("HFT KuCoin Bot (Dynamic ATR TP/SL + Dynamic Leverage + Fast First-Tick Exit) initialising...")
if _cleaned:
    print(f"  [cleanup] Wiped: {', '.join(_cleaned)}")
del _cleaned

# ═══════════════════════════════════════════════════════════════════════════════
# KUCOIN FUTURES REST CLIENT
# ═══════════════════════════════════════════════════════════════════════════════

KUCOIN_FUTURES_BASE = "https://api-futures.kucoin.com"


def _kucoin_sign(api_secret, timestamp, method, endpoint, body=""):
    msg = timestamp + method.upper() + endpoint + body
    return base64.b64encode(
        hmac.new(api_secret.encode("utf-8"), msg.encode("utf-8"), hashlib.sha256).digest()
    ).decode("utf-8")


def _sign_passphrase(api_secret, passphrase):
    return base64.b64encode(
        hmac.new(api_secret.encode("utf-8"), passphrase.encode("utf-8"), hashlib.sha256).digest()
    ).decode("utf-8")


class KuCoinFuturesClient:
    def __init__(self, api_key, api_secret, api_passphrase):
        self.api_key = api_key
        self.api_secret = api_secret
        self._signed_passphrase = _sign_passphrase(api_secret, api_passphrase)

    def _headers(self, method, signed_endpoint, body=""):
        ts = str(int(time.time() * 1000))
        sign = _kucoin_sign(self.api_secret, ts, method, signed_endpoint, body)
        return {
            "KC-API-KEY": self.api_key,
            "KC-API-SIGN": sign,
            "KC-API-TIMESTAMP": ts,
            "KC-API-PASSPHRASE": self._signed_passphrase,
            "KC-API-KEY-VERSION": "2",
            "Content-Type": "application/json",
        }

    def get(self, endpoint, params=None):
        if params:
            qs = "&".join(f"{k}={v}" for k, v in sorted(params.items()))
            signed_path = f"{endpoint}?{qs}"
        else:
            signed_path = endpoint
        url = KUCOIN_FUTURES_BASE + signed_path
        hdrs = self._headers("GET", signed_path)
        resp = requests.get(url, headers=hdrs, timeout=10)
        resp.raise_for_status()
        return resp.json()

    def post(self, endpoint, payload):
        body = json.dumps(payload, separators=(",", ":"))
        url = KUCOIN_FUTURES_BASE + endpoint
        hdrs = self._headers("POST", endpoint, body)
        resp = requests.post(url, headers=hdrs, data=body, timeout=10)
        resp.raise_for_status()
        return resp.json()

    def get_account_overview(self):
        return self.get("/api/v1/account-overview", {"currency": "USDT"})

    def get_klines(self, symbol, granularity, start_ms=None, end_ms=None):
        params = {"symbol": symbol, "granularity": granularity}
        if start_ms:
            params["from"] = start_ms
        if end_ms:
            params["to"] = end_ms
        return self.get("/api/v1/kline/query", params).get("data", [])

    def get_ticker(self, symbol):
        return self.get("/api/v1/ticker", {"symbol": symbol})

    def get_orderbook_snapshot(self, symbol):
        return self.get("/api/v1/level2/snapshot", {"symbol": symbol}).get("data", {})

    def get_position(self, symbol):
        return self.get("/api/v1/position", {"symbol": symbol})

    def get_contract_info(self, symbol):
        return self.get(f"/api/v1/contracts/{symbol}").get("data", {})

    def place_order(self, symbol, side, size, leverage):
        payload = {
            "clientOid": hashlib.md5(f"{time.time()}{side}".encode()).hexdigest(),
            "symbol": symbol,
            "side": side,
            "type": "market",
            "size": size,
            "leverage": str(leverage),
        }
        return self.post("/api/v1/orders", payload)

    def close_position(self, symbol):
        payload = {
            "clientOid": hashlib.md5(str(time.time()).encode()).hexdigest(),
            "symbol": symbol,
            "type": "market",
            "closeOrder": True,
        }
        return self.post("/api/v1/orders", payload)


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG & CREDENTIALS
# ═══════════════════════════════════════════════════════════════════════════════

TRADE_SYMBOL = "XBTUSDTM"
MIN_LEVERAGE = 5
MAX_ALLOWED_LEVERAGE = 100       # Clamped to contract's actual maxLeverage when connected
MARGIN_ALLOCATION_PCT = 0.40     # Portion of available balance per trade
MAX_SL_ROE_CAP = 35.0            # Max target ROE loss at SL to keep leverage proportional to ATR
LOOP_SLEEP = 1.5                 # Faster polling for incoming price updates
MIN_BALANCE_USDT = 5.0
MAX_SPREAD_BPS = 8.0
ENTRY_SCORE_THRESHOLD = 0.35
INVERT_SIGNALS = True            # Flip raw signals when market goes the other way

# Dynamic ATR parameters (1m bars)
ATR_PERIOD = 14
ATR_SL_MULTIPLIER = 1.4          # Tight dynamic stop
ATR_TP_MULTIPLIER = 1.8          # Fast dynamic target
MIN_TP_NET_BUFFER_PCT = 0.015    # Minimum extra price move above RT fees to trigger fast exit

FFT_WINDOW = 256
FFT_HORIZON_BARS = 3
MAX_FFT_PROJ_PCT = 1.50

KUCOIN_TAKER_FEE = 0.0006        # 0.06% per side

try:
    with open("credentials_kucoin.txt", "r") as _f:
        _lines = _f.readlines()
        _API_KEY, _API_SECRET, _API_PASSPHRASE = (
            _lines[0].strip(),
            _lines[1].strip(),
            _lines[2].strip(),
        )
    client = KuCoinFuturesClient(_API_KEY, _API_SECRET, _API_PASSPHRASE)
    API_CONNECTED = True
except Exception as e:
    print(f"  [WARN] API credentials not found or invalid: {e}\n  [WARN] Running in SIMULATION-ONLY mode")
    client, API_CONNECTED = None, False

# ═══════════════════════════════════════════════════════════════════════════════
# DATA HELPERS
# ═══════════════════════════════════════════════════════════════════════════════


def get_account_balance():
    if not API_CONNECTED:
        return 0.0
    try:
        return float(client.get_account_overview()["data"]["availableBalance"])
    except Exception:
        return 0.0


def get_price(symbol):
    if not API_CONNECTED:
        return 0.0
    try:
        return float(client.get_ticker(symbol)["data"]["price"])
    except Exception:
        return 0.0


def get_contract_specs(symbol):
    default_specs = {"multiplier": 0.001, "max_leverage": MAX_ALLOWED_LEVERAGE}
    if not API_CONNECTED:
        return default_specs
    try:
        info = client.get_contract_info(symbol)
        return {
            "multiplier": float(info.get("multiplier", 0.001)),
            "max_leverage": int(min(MAX_ALLOWED_LEVERAGE, float(info.get("maxLeverage", MAX_ALLOWED_LEVERAGE)))),
        }
    except Exception:
        return default_specs


def fetch_orderbook(symbol):
    if not API_CONNECTED:
        return None
    try:
        raw = client.get_orderbook_snapshot(symbol)
        bids = raw.get("bids", []) if isinstance(raw, dict) else []
        asks = raw.get("asks", []) if isinstance(raw, dict) else []
        return {"bids": bids, "asks": asks}
    except Exception as e:
        print(f"  [orderbook] fetch error: {e}")
        return None


def fetch_candle_map(symbol):
    candle_map = {"1m": [], "5m": []}
    if not API_CONNECTED:
        return candle_map
    now_ms = int(time.time() * 1000)
    limit, num_requests = 200, 3  # Faster refresh (600 bars per TF)

    for tf, dur_ms in [("5m", 5 * 60 * 1000), ("1m", 1 * 60 * 1000)]:
        for i in range(num_requests):
            end_ms = now_ms - (i * limit * dur_ms)
            start_ms = end_ms - (limit * dur_ms)
            try:
                for k in reversed(client.get_klines(symbol, int(tf[0]), start_ms=start_ms, end_ms=end_ms)):
                    try:
                        candle_map[tf].append({
                            "time": int(k[0]) / 1000,
                            "open": float(k[1]),
                            "high": float(k[2]),
                            "low": float(k[3]),
                            "close": float(k[4]),
                            "volume": float(k[5]),
                        })
                    except (IndexError, TypeError, ValueError):
                        continue
            except Exception as e:
                print(f"  kline fetch error [{tf}]: {e}")
        candle_map[tf] = sorted(candle_map[tf], key=lambda c: c["time"])[-600:]
    return candle_map


# ═══════════════════════════════════════════════════════════════════════════════
# DYNAMIC ATR, LEVERAGE & EXIT ENGINE
# ═══════════════════════════════════════════════════════════════════════════════


def calculate_atr_1m(candles_1m, period=ATR_PERIOD):
    if len(candles_1m) < period + 2:
        return 0.0
    highs = np.asarray([c["high"] for c in candles_1m], dtype=float)
    lows = np.asarray([c["low"] for c in candles_1m], dtype=float)
    closes = np.asarray([c["close"] for c in candles_1m], dtype=float)
    atr_series = talib.ATR(highs, lows, closes, timeperiod=period)
    val = float(atr_series[-1])
    if not np.isfinite(val) or val <= 0:
        return 0.0
    return val


def compute_dynamic_leverage(entry_price, sl_dist, max_contract_leverage):
    """
    Chooses the highest allowed leverage (up to max_contract_leverage) such that
    hitting the ATR stop loss corresponds to at most MAX_SL_ROE_CAP% ROE.
    """
    if entry_price <= 0 or sl_dist <= 0:
        return MIN_LEVERAGE
    sl_pct = (sl_dist / entry_price) * 100.0
    if sl_pct <= 1e-6:
        return max_contract_leverage
    raw_lev = int(MAX_SL_ROE_CAP / sl_pct)
    return max(MIN_LEVERAGE, min(max_contract_leverage, raw_lev))


def calculate_dynamic_atr_sl_tp(entry_price, side, atr_val, max_contract_leverage):
    """
    Computes dynamic ATR-based TP/SL prices and proportional leverage.
    Ensures TP distance clears round-trip fees + MIN_TP_NET_BUFFER_PCT.
    """
    # Fallback floor if ATR is tiny
    min_atr = entry_price * 0.0004
    eff_atr = max(atr_val, min_atr)

    sl_dist = eff_atr * ATR_SL_MULTIPLIER
    min_tp_dist = entry_price * (KUCOIN_TAKER_FEE * 2 + MIN_TP_NET_BUFFER_PCT / 100.0)
    tp_dist = max(eff_atr * ATR_TP_MULTIPLIER, min_tp_dist)

    lev = compute_dynamic_leverage(entry_price, sl_dist, max_contract_leverage)
    rt_fee_roe_pct = KUCOIN_TAKER_FEE * 2 * lev * 100.0

    if side == "long":
        sl_price = entry_price - sl_dist
        tp_price = entry_price + tp_dist
    else:
        sl_price = entry_price + sl_dist
        tp_price = entry_price - tp_dist

    tp_gross_roe = (tp_dist / entry_price) * 100.0 * lev
    sl_gross_roe = -(sl_dist / entry_price) * 100.0 * lev
    print(f"  [Dynamic ATR] ATR: {eff_atr:.2f} | Leverage Selected: {lev}x (Max Contract: {max_contract_leverage}x)")
    print(
        f"  [Dynamic ATR] TP: {tp_price:.2f} (dist {tp_dist:.2f} | +{tp_gross_roe:.2f}% gross / "
        f"+{tp_gross_roe - rt_fee_roe_pct:.2f}% net ROE)"
    )
    print(f"  [Dynamic ATR] SL: {sl_price:.2f} (dist {sl_dist:.2f} | {sl_gross_roe:.2f}% ROE)")
    return float(sl_price), float(tp_price), int(lev), float(rt_fee_roe_pct), float(eff_atr)


def evaluate_fast_atr_exit(
    side,
    entry_price,
    current_price,
    sl_price,
    tp_price,
    leverage,
    rt_fee_roe_pct,
    peak_price=None,
    prev_price=None,
    ob_imb=0.0,
):
    """
    Fast exit on first incoming profitable move:
      1. DYNAMIC_ATR_TP: price hits dynamic ATR take-profit
      2. DYNAMIC_ATR_SL: price hits dynamic ATR stop-loss
      3. FIRST_PROFIT_TICK_EXIT: once net ROE turns positive and a new price update ticks
         back against the position (or orderbook flips), exit immediately to lock profit
    """
    if entry_price <= 0 or current_price <= 0:
        return False, None, 0.0, 0.0, current_price

    if side == "long":
        raw_move_pct = ((current_price - entry_price) / entry_price) * 100.0
        hit_tp = current_price >= tp_price
        hit_sl = current_price <= sl_price
        peak = current_price if peak_price is None else max(peak_price, current_price)
        ticked_back = prev_price is not None and current_price < prev_price and current_price < peak
        adverse_ob = ob_imb < -0.30
    else:
        raw_move_pct = ((entry_price - current_price) / entry_price) * 100.0
        hit_tp = current_price <= tp_price
        hit_sl = current_price >= sl_price
        peak = current_price if peak_price is None else min(peak_price, current_price)
        ticked_back = prev_price is not None and current_price > prev_price and current_price > peak
        adverse_ob = ob_imb > 0.30

    gross_roe = raw_move_pct * leverage
    net_roe = gross_roe - rt_fee_roe_pct

    if hit_tp:
        return True, "DYNAMIC_ATR_TP", net_roe, gross_roe, peak
    if hit_sl:
        return True, "DYNAMIC_ATR_SL", net_roe, gross_roe, peak

    # Exit fast after first positive net-profit price incoming starts pulling back or OB flips
    if net_roe > 0.15 and (ticked_back or adverse_ob):
        reason = "FIRST_PROFIT_OB_EXIT" if adverse_ob else "FIRST_PROFIT_PULLBACK"
        return True, reason, net_roe, gross_roe, peak

    return False, None, net_roe, gross_roe, peak


# ═══════════════════════════════════════════════════════════════════════════════
# ORDERBOOK + FFT + LOCAL/MAJOR REVERSAL LOGIC
# ═══════════════════════════════════════════════════════════════════════════════


def compute_orderbook_imbalance(orderbook_data, levels=12, decay=0.85):
    if not orderbook_data:
        return 0.0, 0.0

    bids = orderbook_data.get("bids") or []
    asks = orderbook_data.get("asks") or []
    if not bids or not asks:
        return 0.0, 0.0

    best_bid = float(bids[0][0])
    best_ask = float(asks[0][0])
    if best_bid <= 0 or best_ask <= 0 or best_ask < best_bid:
        return 0.0, 0.0

    mid = 0.5 * (best_bid + best_ask)
    spread_bps = ((best_ask - best_bid) / mid) * 10000.0

    weights = np.array([decay ** i for i in range(levels)], dtype=float)
    bid_sizes = np.array([float(x[1]) for x in bids[:levels]], dtype=float)
    ask_sizes = np.array([float(x[1]) for x in asks[:levels]], dtype=float)

    w_bids = float(np.sum(bid_sizes * weights[: len(bid_sizes)]))
    w_asks = float(np.sum(ask_sizes * weights[: len(ask_sizes)]))
    denom = w_bids + w_asks
    if denom <= 1e-9:
        return 0.0, float(spread_bps)

    imbalance = float((w_bids - w_asks) / denom)
    return max(-1.0, min(1.0, imbalance)), float(spread_bps)


def analyze_fft_cycle_forecast(closes_1m, window=FFT_WINDOW, horizon_bars=FFT_HORIZON_BARS):
    arr = np.asarray(closes_1m, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if len(arr) < max(64, window):
        return 0.0, 0.0

    seg = arr[-window:]
    log_p = np.log(seg)
    t = np.arange(len(log_p), dtype=float)

    slope, intercept = np.polyfit(t, log_p, 1)
    detrended = log_p - (slope * t + intercept)

    n = len(detrended)
    win = np.hanning(n)
    win_norm = np.sum(win) / n if np.sum(win) > 0 else 1.0
    spec = fft(detrended * win) / win_norm
    freqs = fftfreq(n, d=1.0)

    min_f, max_f = 1.0 / 64.0, 1.0 / 6.0
    band_mask = (np.abs(freqs) >= min_f) & (np.abs(freqs) <= max_f)
    if not np.any(band_mask):
        return 0.0, 0.0

    band_indices = np.where(band_mask)[0]
    mags = np.abs(spec[band_indices])
    top_k = band_indices[np.argsort(mags)[-4:]]

    def eval_cycle(t_val):
        val = 0.0
        for idx in top_k:
            f = freqs[idx]
            c = spec[idx]
            val += np.real(c * np.exp(1j * 2.0 * np.pi * f * t_val))
        return val

    delta_cyc = eval_cycle(n - 1 + horizon_bars) - eval_cycle(n - 1)
    proj_log_move = delta_cyc + slope * horizon_bars
    raw_proj_pct = float((np.exp(proj_log_move) - 1.0) * 100.0)
    proj_pct = max(-MAX_FFT_PROJ_PCT, min(MAX_FFT_PROJ_PCT, raw_proj_pct))

    ret_std = max(float(np.std(np.diff(log_p))), 0.0005)
    scale = ret_std * np.sqrt(horizon_bars) * 3.0
    bias = float(np.tanh(proj_log_move / scale))
    return bias, proj_pct


def detect_reversals(candles_1m, candles_5m):
    c1 = np.asarray([c["close"] for c in candles_1m], dtype=float)
    o1 = np.asarray([c["open"] for c in candles_1m], dtype=float)
    h1 = np.asarray([c["high"] for c in candles_1m], dtype=float)
    l1 = np.asarray([c["low"] for c in candles_1m], dtype=float)

    c5 = np.asarray([c["close"] for c in candles_5m], dtype=float)
    h5 = np.asarray([c["high"] for c in candles_5m], dtype=float)
    l5 = np.asarray([c["low"] for c in candles_5m], dtype=float)

    out = {
        "local_long": False,
        "local_short": False,
        "major_bullish_shift": False,
        "major_bearish_shift": False,
        "z_score_1m": 0.0,
    }
    if len(c1) < 35 or len(c5) < 35:
        return out

    lb = 20
    mean_20 = float(np.mean(c1[-lb:]))
    std_20 = float(np.std(c1[-lb:]))
    z = (c1[-1] - mean_20) / std_20 if std_20 > 1e-9 else 0.0
    out["z_score_1m"] = float(z)

    rng_1m = max(float(h1[-1] - l1[-1]), 1e-9)
    lower_wick_ratio = (min(float(c1[-1]), float(o1[-1])) - float(l1[-1])) / rng_1m
    upper_wick_ratio = (float(h1[-1]) - max(float(c1[-1]), float(o1[-1]))) / rng_1m

    out["local_long"] = bool(z <= -1.4 and c1[-1] > c1[-2] and lower_wick_ratio >= 0.30)
    out["local_short"] = bool(z >= 1.4 and c1[-1] < c1[-2] and upper_wick_ratio >= 0.30)

    ema10 = talib.EMA(c5, timeperiod=10)
    ema30 = talib.EMA(c5, timeperiod=30)
    if all(np.isfinite(x) for x in [ema10[-1], ema30[-1], ema10[-2], ema30[-2]]):
        prior_high_5m = float(np.max(h5[-13:-1]))
        prior_low_5m = float(np.min(l5[-13:-1]))
        out["major_bullish_shift"] = bool(
            c5[-1] > prior_high_5m and ema10[-2] <= ema30[-2] and ema10[-1] > ema30[-1]
        )
        out["major_bearish_shift"] = bool(
            c5[-1] < prior_low_5m and ema10[-2] >= ema30[-2] and ema10[-1] < ema30[-1]
        )

    return out


def compute_signals(candle_map, orderbook_data=None):
    candles_1m = candle_map.get("1m", [])
    candles_5m = candle_map.get("5m", [])
    if len(candles_1m) < 70 or len(candles_5m) < 40:
        return None

    closes_1m = np.asarray([c["close"] for c in candles_1m], dtype=float)
    live_price = get_price(TRADE_SYMBOL)
    if live_price <= 0:
        live_price = float(closes_1m[-1])

    ob_imb, spread_bps = compute_orderbook_imbalance(orderbook_data)
    fft_bias, fft_proj_pct = analyze_fft_cycle_forecast(closes_1m)
    rev = detect_reversals(candles_1m, candles_5m)
    atr_1m = calculate_atr_1m(candles_1m)

    spread_ok = (orderbook_data is None) or (spread_bps <= MAX_SPREAD_BPS)

    raw_long_rev = rev["local_long"] and not rev["major_bearish_shift"]
    raw_short_rev = rev["local_short"] and not rev["major_bullish_shift"]

    if INVERT_SIGNALS:
        eff_long_rev = raw_short_rev
        eff_short_rev = raw_long_rev
        eff_fft_bias = -fft_bias
    else:
        eff_long_rev = raw_long_rev
        eff_short_rev = raw_short_rev
        eff_fft_bias = fft_bias

    rev_term = (1.0 if eff_long_rev else 0.0) - (1.0 if eff_short_rev else 0.0)
    score = 0.45 * ob_imb + 0.35 * eff_fft_bias + 0.20 * rev_term

    is_long = False
    is_short = False
    setup_type = "NONE"

    if spread_ok:
        if score >= ENTRY_SCORE_THRESHOLD and ob_imb > -0.15:
            is_long = True
            setup_type = "INV_LONG" if INVERT_SIGNALS else "LONG"
        elif score <= -ENTRY_SCORE_THRESHOLD and ob_imb < 0.15:
            is_short = True
            setup_type = "INV_SHORT" if INVERT_SIGNALS else "SHORT"

    return {
        "price": float(live_price),
        "atr_1m": float(atr_1m),
        "is_long": is_long,
        "is_short": is_short,
        "setup_type": setup_type,
        "score": float(score),
        "ob_imb": float(ob_imb),
        "spread_bps": float(spread_bps),
        "spread_ok": bool(spread_ok),
        "fft_bias": float(fft_bias),
        "eff_fft_bias": float(eff_fft_bias),
        "fft_proj_pct": float(fft_proj_pct),
        "rev": rev,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# STATE & JOURNALING
# ═══════════════════════════════════════════════════════════════════════════════


def save_trade_state(state):
    try:
        with open(TRADE_STATE_FILE, "w") as f:
            json.dump(state, f, indent=2)
    except Exception as e:
        print(f"  [state] save error: {e}")


def load_trade_state():
    if not os.path.exists(TRADE_STATE_FILE):
        return None
    try:
        with open(TRADE_STATE_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return None


def clear_trade_state():
    try:
        if os.path.exists(TRADE_STATE_FILE):
            os.remove(TRADE_STATE_FILE)
    except Exception:
        pass


def write_trade_to_journal(trade_result):
    mode = trade_result.get("mode", "LIVE")
    line = (
        f"{'='*60}\n"
        f"MODE: {mode}\n"
        f"TYPE: {trade_result.get('type', 'N/A').upper()}\n"
        f"SETUP: {trade_result.get('setup_type', 'N/A')}\n"
        f"ENTRY TIME: {trade_result.get('entry_time', 'N/A')}\n"
        f"EXIT TIME: {trade_result.get('exit_time', 'N/A')}\n"
        f"DURATION: {trade_result.get('duration', 'N/A')}\n"
        f"ENTRY PRICE: {trade_result.get('entry_price', 0):.2f}\n"
        f"EXIT PRICE: {trade_result.get('exit_price', 0):.2f}\n"
        f"PRICE CHANGE: {trade_result.get('price_change_pct', 0):+.4f}%\n"
        f"GROSS ROE: {trade_result.get('gross_roe', 0):+.2f}%\n"
        f"RT FEE DEDUCTED: {trade_result.get('rt_fee_pct', 0):.2f}%\n"
        f"NET ROE: {trade_result.get('roe', 0):+.2f}%\n"
        f"LEVERAGE USED: {trade_result.get('leverage', 0)}x\n"
        f"ATR AT ENTRY: {trade_result.get('atr', 0):.2f}\n"
        f"REASON: {trade_result.get('reason', 'N/A')}\n"
        f"STRATEGY: Dynamic ATR TP/SL + Dynamic Lev + Fast Exit\n"
        f"{'='*60}\n\n"
    )
    try:
        with open(TRADES_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception as e:
        print(f"  [journal] write error: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# ORDER EXECUTION & POSITION MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════


def execute_entry(symbol, side, balance, price, leverage, multiplier):
    try:
        margin_to_use = balance * MARGIN_ALLOCATION_PCT
        contracts = max(1, int((margin_to_use * leverage) / (price * multiplier)))
        resp = client.place_order(symbol, side, contracts, leverage)
        if resp.get("data", {}).get("orderId"):
            print(f"  >>> {side.upper()} PLACED: {contracts} contracts @ ~{price:.2f} ({leverage}x)")
            return True
        print(f"  [ORDER FAIL] {side.upper()} [{resp.get('code')}]: {resp.get('msg')}")
        return False
    except Exception as e:
        print(f"  [ORDER ERROR] {side.upper()}: {e}")
        return False


def get_position_info(symbol):
    empty = {"is_open": False, "roe_pct": 0.0, "entry_price": 0.0, "mark_price": 0.0, "side": None, "size": 0}
    if not API_CONNECTED:
        return empty
    try:
        data = client.get_position(symbol).get("data", {})
        size = float(data.get("currentQty", 0) or 0)
        if size == 0:
            return empty
        upnl = float(data.get("unrealisedPnl", 0) or 0)
        margin = float(data.get("posMargin", 0) or 0)
        return {
            "is_open": True,
            "side": "long" if size > 0 else "short",
            "entry_price": float(data.get("avgEntryPrice", 0)),
            "mark_price": float(data.get("markPrice", 0)),
            "roe_pct": (upnl / margin * 100) if margin else 0.0,
            "size": size,
        }
    except Exception:
        return empty


def format_duration(start_dt, end_dt):
    total_sec = max(0, int((end_dt - start_dt).total_seconds()))
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def print_signals(sig):
    rev = sig["rev"]
    print(f"  1. Orderbook Imbalance: {sig['ob_imb']:+.3f} | Spread: {sig['spread_bps']:.2f} bps (OK={sig['spread_ok']})")
    print(
        f"  2. FFT Raw/Eff Bias:    {sig['fft_bias']:+.3f} / {sig['eff_fft_bias']:+.3f} | "
        f"Capped Move: {sig['fft_proj_pct']:+.4f}%"
    )
    print(f"  3. ATR (1m, {ATR_PERIOD}):        {sig['atr_1m']:.2f}")
    print(
        f"  4. Local Reversal (1m): z={rev['z_score_1m']:+.2f} | "
        f"LocalLong={rev['local_long']} | LocalShort={rev['local_short']}"
    )
    print(
        f"  5. Major Shift (5m):    BullShift={rev['major_bullish_shift']} | "
        f"BearShift={rev['major_bearish_shift']}"
    )
    print(
        f"  6. Score (Inv={INVERT_SIGNALS}):   {sig['score']:+.3f} | "
        f"LONG={sig['is_long']} | SHORT={sig['is_short']} | Setup={sig['setup_type']}"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TRADING LOOP
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    specs = get_contract_specs(TRADE_SYMBOL)
    max_contract_lev = specs["max_leverage"]
    multiplier = specs["multiplier"]

    print(f"\n{'='*60}")
    print("HFT KuCoin Bot Configuration:")
    print(f"{'='*60}")
    print(f"Symbol:              {TRADE_SYMBOL}")
    print(f"Leverage Range:      {MIN_LEVERAGE}x – {max_contract_lev}x (Dynamic via ATR)")
    print(f"ATR SL/TP Mult:      {ATR_SL_MULTIPLIER}x SL / {ATR_TP_MULTIPLIER}x TP")
    print(f"Invert Signals:      {INVERT_SIGNALS}")
    print(f"Max Spread Guard:    {MAX_SPREAD_BPS:.2f} bps")
    print(f"API Connected:       {API_CONNECTED}")
    print(f"{'='*60}\n")

    saved_state = load_trade_state()
    if saved_state:
        print("  [recovery] Found leftover state:")
        print(f"    Mode/Side: {saved_state.get('mode')} {saved_state.get('side')} @ {saved_state.get('entry_price', 0):.2f}")

    loop_count = 0

    while True:
        try:
            now = datetime.datetime.now()
            now_str = now.strftime("%Y-%m-%d %H:%M:%S")
            loop_count += 1

            candle_map = fetch_candle_map(TRADE_SYMBOL)
            orderbook = fetch_orderbook(TRADE_SYMBOL)
            pos = get_position_info(TRADE_SYMBOL)
            current_price = get_price(TRADE_SYMBOL)
            if current_price <= 0 and candle_map["1m"]:
                current_price = float(candle_map["1m"][-1]["close"])

            balance = get_account_balance()
            has_sufficient_balance = balance >= MIN_BALANCE_USDT

            # ── LIVE POSITION MANAGEMENT ──────────────────────────────────────
            if pos["is_open"]:
                side = pos["side"]
                entry_price = pos["entry_price"]
                mark_price = pos["mark_price"] if pos["mark_price"] > 0 else current_price
                ob_imb, _ = compute_orderbook_imbalance(orderbook)

                if saved_state is None:
                    atr_now = calculate_atr_1m(candle_map["1m"])
                    sl_p, tp_p, lev_used, rt_fee_pct, eff_atr = calculate_dynamic_atr_sl_tp(
                        entry_price, side, atr_now, max_contract_lev
                    )
                    saved_state = {
                        "active": True,
                        "mode": "LIVE",
                        "side": side,
                        "entry_price": entry_price,
                        "sl": sl_p,
                        "tp": tp_p,
                        "leverage": lev_used,
                        "rt_fee_roe_pct": rt_fee_pct,
                        "atr": eff_atr,
                        "peak_price": mark_price,
                        "prev_price": mark_price,
                        "entry_time": now_str,
                        "setup_type": "RECOVERED",
                    }

                should_exit, reason, net_roe, gross_roe, new_peak = evaluate_fast_atr_exit(
                    side=side,
                    entry_price=entry_price,
                    current_price=mark_price,
                    sl_price=saved_state["sl"],
                    tp_price=saved_state["tp"],
                    leverage=saved_state["leverage"],
                    rt_fee_roe_pct=saved_state["rt_fee_roe_pct"],
                    peak_price=saved_state.get("peak_price"),
                    prev_price=saved_state.get("prev_price"),
                    ob_imb=ob_imb,
                )

                saved_state["peak_price"] = new_peak
                saved_state["prev_price"] = mark_price
                save_trade_state(saved_state)

                if loop_count % 5 == 0:
                    print(f"\n[{now_str}] ╔══════ LIVE POSITION ({saved_state['leverage']}x) ══════╗")
                    print(
                        f"  Side: {side.upper()} | Entry: {entry_price:.2f} | Mark: {mark_price:.2f} | "
                        f"Net ROE: {net_roe:+.2f}% | TP: {saved_state['tp']:.2f} | SL: {saved_state['sl']:.2f}"
                    )
                    print("  ══════════════════════════════════════")

                if should_exit and reason:
                    print(f"  >>> [{reason}] Triggered at {net_roe:+.2f}% Net ROE. Closing...")
                    client.close_position(TRADE_SYMBOL)
                    price_change_pct = (
                        ((mark_price - entry_price) / entry_price) * 100.0
                        if side == "long"
                        else ((entry_price - mark_price) / entry_price) * 100.0
                    )
                    start_dt = datetime.datetime.strptime(saved_state["entry_time"], "%Y-%m-%d %H:%M:%S")
                    trade_result = {
                        "mode": "LIVE",
                        "type": side,
                        "setup_type": saved_state.get("setup_type", "UNKNOWN"),
                        "entry_time": saved_state["entry_time"],
                        "exit_time": now_str,
                        "entry_price": entry_price,
                        "exit_price": mark_price,
                        "price_change_pct": price_change_pct,
                        "gross_roe": gross_roe,
                        "rt_fee_pct": saved_state["rt_fee_roe_pct"],
                        "roe": net_roe,
                        "leverage": saved_state["leverage"],
                        "atr": saved_state.get("atr", 0.0),
                        "duration": format_duration(start_dt, now),
                        "reason": reason,
                    }
                    write_trade_to_journal(trade_result)
                    clear_trade_state()
                    saved_state = None
                    print(f"  [TRADE CLOSED] Written to {TRADES_LOG_FILE}")

                time.sleep(LOOP_SLEEP)
                continue

            # ── SIMULATION POSITION MANAGEMENT ────────────────────────────────
            if saved_state and saved_state.get("mode") == "SIMULATION":
                sim_entry = float(saved_state["entry_price"])
                sim_side = saved_state["side"]
                sim_entry_time = saved_state["entry_time"]
                ob_imb, _ = compute_orderbook_imbalance(orderbook)

                should_exit, reason, net_roe, gross_roe, new_peak = evaluate_fast_atr_exit(
                    side=sim_side,
                    entry_price=sim_entry,
                    current_price=current_price,
                    sl_price=saved_state["sl"],
                    tp_price=saved_state["tp"],
                    leverage=saved_state["leverage"],
                    rt_fee_roe_pct=saved_state["rt_fee_roe_pct"],
                    peak_price=saved_state.get("peak_price"),
                    prev_price=saved_state.get("prev_price"),
                    ob_imb=ob_imb,
                )

                saved_state["peak_price"] = new_peak
                saved_state["prev_price"] = current_price
                save_trade_state(saved_state)

                if loop_count % 5 == 0:
                    start_dt = datetime.datetime.strptime(sim_entry_time, "%Y-%m-%d %H:%M:%S")
                    print(f"\n[{now_str}] ╔══════ SIM POSITION ({saved_state['leverage']}x) ══════╗")
                    print(
                        f"  Side: {sim_side.upper()} | Entry: {sim_entry:.2f} | Now: {current_price:.2f} | "
                        f"Net ROE: {net_roe:+.2f}% | TP: {saved_state['tp']:.2f} | SL: {saved_state['sl']:.2f} | "
                        f"Elapsed: {format_duration(start_dt, now)}"
                    )
                    print("  ═════════════════════════════════════")

                if should_exit and reason:
                    print(f"  >>> [SIM {reason}] Triggered at {net_roe:+.2f}% Net ROE")
                    price_change_pct = (
                        ((current_price - sim_entry) / sim_entry) * 100.0
                        if sim_side == "long"
                        else ((sim_entry - current_price) / sim_entry) * 100.0
                    )
                    start_dt = datetime.datetime.strptime(sim_entry_time, "%Y-%m-%d %H:%M:%S")
                    trade_result = {
                        "mode": "SIMULATION",
                        "type": sim_side,
                        "setup_type": saved_state.get("setup_type", "SIM"),
                        "entry_time": sim_entry_time,
                        "exit_time": now_str,
                        "entry_price": sim_entry,
                        "exit_price": current_price,
                        "price_change_pct": price_change_pct,
                        "gross_roe": gross_roe,
                        "rt_fee_pct": saved_state["rt_fee_roe_pct"],
                        "roe": net_roe,
                        "leverage": saved_state["leverage"],
                        "atr": saved_state.get("atr", 0.0),
                        "duration": format_duration(start_dt, now),
                        "reason": reason,
                    }
                    write_trade_to_journal(trade_result)
                    clear_trade_state()
                    saved_state = None
                    print(f"  [SIM TRADE CLOSED] Written to {TRADES_LOG_FILE}")

                time.sleep(LOOP_SLEEP)
                continue

            if saved_state and saved_state.get("mode") == "LIVE" and not pos["is_open"]:
                print("  [recovery] Live state active but no position on exchange. Clearing state.")
                clear_trade_state()
                saved_state = None

            # ── FLAT SCANNER ──────────────────────────────────────────────────
            if not pos["is_open"] and not saved_state:
                sig = compute_signals(candle_map, orderbook_data=orderbook)
                if not sig:
                    if loop_count % 20 == 0:
                        print(f"[{now_str}] Gathering 1m + 5m data...")
                    time.sleep(LOOP_SLEEP)
                    continue

                if loop_count % 5 == 0:
                    print(f"\n[{now_str}] Scanning (FLAT) @ {sig['price']:.2f}:")
                    print_signals(sig)
                    print(f"  Balance: {balance:.2f} USDT | Sufficient: {has_sufficient_balance}")

                if sig["is_long"] or sig["is_short"]:
                    side = "long" if sig["is_long"] else "short"
                    order_side = "buy" if side == "long" else "sell"
                    print(f"\n  *** SIGNAL TRIGGERED: {side.upper()} ({sig['setup_type']}) ***")

                    sl_price, tp_price, lev_used, rt_fee_pct, eff_atr = calculate_dynamic_atr_sl_tp(
                        sig["price"], side, sig["atr_1m"], max_contract_lev
                    )

                    if has_sufficient_balance:
                        if execute_entry(TRADE_SYMBOL, order_side, balance, sig["price"], lev_used, multiplier):
                            saved_state = {
                                "active": True,
                                "mode": "LIVE",
                                "side": side,
                                "setup_type": sig["setup_type"],
                                "entry_price": sig["price"],
                                "sl": sl_price,
                                "tp": tp_price,
                                "leverage": lev_used,
                                "rt_fee_roe_pct": rt_fee_pct,
                                "atr": eff_atr,
                                "peak_price": sig["price"],
                                "prev_price": sig["price"],
                                "entry_time": now_str,
                            }
                            save_trade_state(saved_state)
                    else:
                        print(f"  [SIMULATION] Starting SIMULATED {side.upper()} @ {lev_used}x...")
                        saved_state = {
                            "active": True,
                            "mode": "SIMULATION",
                            "side": side,
                            "setup_type": sig["setup_type"],
                            "entry_price": sig["price"],
                            "sl": sl_price,
                            "tp": tp_price,
                            "leverage": lev_used,
                            "rt_fee_roe_pct": rt_fee_pct,
                            "atr": eff_atr,
                            "peak_price": sig["price"],
                            "prev_price": sig["price"],
                            "entry_time": now_str,
                        }
                        save_trade_state(saved_state)

            time.sleep(LOOP_SLEEP)

        except KeyboardInterrupt:
            print("\n[Bot] Shutting down safely.")
            break
        except Exception as e:
            print(f"\n[CRITICAL ERROR] {e}")
            import traceback
            traceback.print_exc()
            time.sleep(5)


if __name__ == "__main__":
    main()