#!/usr/bin/env python3
"""
FFT Scalper 15s — KuCoin Futures Edition with Kraken Futures data feed (v2)
=============================================================================
Data feed:
  - 15s TF  : REAL-TIME, aggregated from the Kraken Futures WebSocket trade
              feed (wss://futures.kraken.com/ws/v1) as trades stream in.
              Each individual trade {side, qty, price, time} is bucketed into
              a 15-second grid. buy_vol / sell_vol are tracked natively from
              the trade side, so volume confirmation no longer needs the
              close>=open heuristic.
  - 1m  TF  : HISTORICAL, fetched from the Kraken Futures REST chart endpoint
              https://futures.kraken.com/api/charts/v1/trade/{symbol}/1m
              (returns up to 2000 candles, ~33h of history).
              Polled every minute; cached between polls.
  - Backtest warmup: Kraken Futures REST has no native 15s history, so the
              instant backtest uses 1m candles linearly resampled to 15s
              (forward interpolation of close prices). As the WebSocket
              trade buffer accumulates real 15s bars over time, the live FFT
              window migrates from resampled 1m -> native 15s automatically.

Strategy (unchanged from v1):
  1m backup: argmin/argmax of last 500 1m bars.
    LL (argmin) more recent than HH (argmax) -> UP cycle, LONG bias.
    HH (argmax) more recent than LL (argmin) -> DROP cycle, SHORT bias.
    --ext-max-age N: skip if latest extreme is older than N 1m bars.

  15s FFT: spectrum of last 500 detrended 15s log-prices.
    Per-bin contribution at LL and HH positions:
        contrib(k, t) = spectrum[k] * exp(2*pi*i*k*t/N) / N
    LL frequency  = bin with most-negative real(contrib) at LL position
    HH frequency  = bin with most-positive real(contrib) at HH position
    Strongest bins summed into a complex cosine-circuit signal whose phase
    gives cos(phi) (bounded stationary cosine), a unit-circle I/Q pair, and
    a 5-minute price forecast (horizon = 20 bars).
    Entries timed by phase quadrant (bottom / rise / top / fall).

  Volume confirmation: taker-buy delta must agree with direction; unusual
    volume OR fresh 3-bar flow reversal also confirms. Uses buy_vol/sell_vol
    from Kraken trade-side data when available.

  Dynamic TP/SL: SL = max(forecast-adverse, ATR*1.5, swing-structure); TP
    capped by forecast peak/trough, floored by ATR*2 and SL*payoff_min.
    Reject unless payoff_ratio >= 1.5, payoff_after_fees >= 1.2, win prob >
    break-even.

  Trade management: BE move at half-TP, ATR-trailing stop after BE, TP
    shrinks toward time-stop, time stop 15s..5min.

  ML: online logistic regression (SGD) over 12 features, optional GBDT
    (LightGBM or sklearn GBC fallback). Every raw signal that clears the
    cost gate opens a shadow trade; outcomes train the ML. Live trade only
    taken when recent shadow expectancy > 0 and meta-label probability
    (primary + ML) clears break-even.

  Instant backtest: 12-hour replay (~2880 15s bars) runs in seconds on
    startup to warm up the shadow history and ML before live signals fire.

  New features from the paper (section 9): Hurst regime gate, multi-window
    phase agreement (100/250/500), order-book imbalance (Kraken top-of-book),
    maker-fill probability model, meta-labelling.

Default 25x leverage on KuCoin Futures. Paper-only by default; --live
enables execution. KuCoin is used purely for execution; Kraken Futures is
the data feed.

Usage:
    python auto25x_fft.py --sim --plot                  # synthetic, with plot
    python auto25x_fft.py                               # Kraken WS + REST, paper trading
    python auto25x_fft.py --kraken-symbol PF_ETHUSD     # ETH perp
    python auto25x_fft.py --ext-max-age 120             # 2h freshness gate
    python auto25x_fft.py --live                        # KuCoin execution
    python auto25x_fft.py --no-websocket                # poll /recent-trades instead of WS
"""

# ============================================================================
# IMPORTS
# ============================================================================
import os
import gc
import time
import json
import math
import hmac
import base64
import hashlib
import argparse
import datetime
import traceback
import threading
from collections import deque

import numpy as np
import requests
from scipy.fft import fft, fftfreq

# Optional dependencies (graceful fallbacks)
try:
    import talib
    HAVE_TALIB = True
except ImportError:
    HAVE_TALIB = False

try:
    from sklearn.linear_model import SGDClassifier
    HAVE_SKLEARN = True
except ImportError:
    HAVE_SKLEARN = False

try:
    import lightgbm as lgb
    HAVE_LGB = True
except ImportError:
    HAVE_LGB = False

try:
    import websocket
    HAVE_WS = True
except ImportError:
    HAVE_WS = False


# ============================================================================
# ARGPARSE
# ============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="FFT Scalper 15s — Kraken Futures data + KuCoin execution")
    p.add_argument("--kraken-symbol", default="PF_XBTUSD",
                   help="Kraken Futures symbol for the data feed (default PF_XBTUSD = BTC perp)")
    p.add_argument("--kucoin-symbol", default="XBTUSDTM",
                   help="KuCoin futures contract for execution (default XBTUSDTM)")
    p.add_argument("--leverage", type=int, default=25)
    p.add_argument("--window-15s", type=int, default=500,
                   help="FFT window in 15s bars (default 500)")
    p.add_argument("--window-1m", type=int, default=500,
                   help="1m backup window in bars (default 500)")
    p.add_argument("--horizon", type=int, default=20,
                   help="FFT forecast horizon in 15s bars (default 20 = 5 min)")
    p.add_argument("--top-bins", type=int, default=4,
                   help="Number of strongest FFT bins summed into the cosine circuit")
    p.add_argument("--ext-max-age", type=int, default=None,
                   help="Skip setup if latest 1m extreme is older than N bars (default off)")
    p.add_argument("--fee-per-side", type=float, default=0.0002,
                   help="Maker fee fraction per side (default 2 bps)")
    p.add_argument("--taker-fee-per-side", type=float, default=0.0006,
                   help="Taker fee fraction per side (default 6 bps)")
    p.add_argument("--payoff-min", type=float, default=1.5,
                   help="Minimum gross payoff ratio (TP/SL)")
    p.add_argument("--payoff-after-fees-min", type=float, default=1.2,
                   help="Minimum payoff ratio after fees")
    p.add_argument("--time-stop-sec", type=int, default=300,
                   help="Max trade duration in seconds (default 300 = 5 min)")
    p.add_argument("--min-trade-sec", type=int, default=15,
                   help="Min trade duration in seconds (default 15)")
    p.add_argument("--sim", action="store_true",
                   help="Run on synthetic data, run backtest and exit")
    p.add_argument("--plot", action="store_true",
                   help="Save a diagnostic plot of the FFT / cosine circuit")
    p.add_argument("--live", action="store_true",
                   help="Enable live KuCoin order execution (default off = paper)")
    p.add_argument("--ml", choices=["none", "logistic", "gbdt"], default="logistic",
                   help="ML model to use (default logistic)")
    p.add_argument("--loop-sleep", type=float, default=3.0,
                   help="Sleep between live loops in seconds")
    p.add_argument("--backtest-bars", type=int, default=2880,
                   help="Number of 15s bars for instant backtest replay (default 2880 = 12h)")
    p.add_argument("--no-backtest", action="store_true",
                   help="Skip the instant backtest on startup")
    p.add_argument("--no-websocket", action="store_true",
                   help="Poll /recent-trades REST instead of opening a WebSocket")
    p.add_argument("--ws-reconnect-sec", type=float, default=5.0,
                   help="WebSocket reconnect delay in seconds")
    p.add_argument("--min-balance", type=float, default=5.0,
                   help="Minimum USDT balance to take live trades")
    p.add_argument("--warmup-sec", type=float, default=30.0,
                   help="Wait at least N seconds for trade buffer to accumulate before first signal")
    return p.parse_args()


ARGS = parse_args()

# ============================================================================
# CONSTANTS / FILES
# ============================================================================
TRADE_STATE_FILE = "trade_state.json"
TRADES_LOG_FILE = "trades.txt"
ANALYTICS_FILE = "analytics.json"
ML_MODEL_FILE = "fft_scalper_ml.npz"
BACKTEST_FILE = "fft_scalper_backtest.json"
SHADOW_FILE = "fft_scalper_shadow.json"

KRAKEN_FUTURES_REST = "https://futures.kraken.com"
KRAKEN_FUTURES_REST_CHARTS_PREFIX = "/api/charts/v1"
KRAKEN_FUTURES_DERIV_PREFIX = "/derivatives/api/v3"
KRAKEN_FUTURES_WS = "wss://futures.kraken.com/ws/v1"
KUCOIN_FUTURES_BASE = "https://api-futures.kucoin.com"

N_FEATURES = 12


def clean_trades_file():
    try:
        with open(TRADES_LOG_FILE, "w", encoding="utf-8") as f:
            f.write("")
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
print("FFT Scalper 15s (Kraken Futures data + KuCoin execution) initialising...")
print(f"  [config] kraken={ARGS.kraken_symbol} | kucoin={ARGS.kucoin_symbol} | "
      f"lev={ARGS.leverage}x | sim={ARGS.sim} | live={ARGS.live} | ml={ARGS.ml} | "
      f"ws={'off' if ARGS.no_websocket else 'on'}")
if _cleaned:
    print(f"  [cleanup] wiped: {', '.join(_cleaned)}")
del _cleaned

# ============================================================================
# KUCOIN FUTURES REST CLIENT (preserved — execution only)
# ============================================================================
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

    def get_ticker(self, symbol):
        return self.get("/api/v1/ticker", {"symbol": symbol})

    def get_position(self, symbol):
        return self.get("/api/v1/position", {"symbol": symbol})

    def place_order(self, symbol, side, size, leverage):
        payload = {
            "clientOid": hashlib.md5(f"{time.time()}{side}".encode()).hexdigest(),
            "symbol": symbol, "side": side, "type": "market",
            "size": size, "leverage": str(leverage),
        }
        return self.post("/api/v1/orders", payload)

    def close_position(self, symbol):
        payload = {
            "clientOid": hashlib.md5(str(time.time()).encode()).hexdigest(),
            "symbol": symbol, "type": "market", "closeOrder": True,
        }
        return self.post("/api/v1/orders", payload)


KUCOIN_CLIENT = None
KUCOIN_CONNECTED = False
if ARGS.live and not ARGS.sim:
    try:
        with open("credentials_kucoin.txt", "r") as _f:
            _lines = _f.readlines()
            _API_KEY = _lines[0].strip()
            _API_SECRET = _lines[1].strip()
            _API_PASSPHRASE = _lines[2].strip()
        KUCOIN_CLIENT = KuCoinFuturesClient(_API_KEY, _API_SECRET, _API_PASSPHRASE)
        KUCOIN_CONNECTED = True
        print("  [kucoin] connected for live execution")
    except Exception as e:
        print(f"  [WARN] KuCoin credentials not found ({e}); paper-only mode")

# ============================================================================
# KRAKEN FUTURES CLIENT (REST + WebSocket — data feed)
# ============================================================================
class KrakenFuturesClient:
    """Kraken Futures REST + WebSocket client.

    REST:
      - GET /api/charts/v1/trade/{symbol}/{resolution}  -> historical OHLC
        (resolutions: 1m, 5m, 15m, 30m, 1h, 4h, 12h, 1d; returns up to 2000 candles)
      - GET /derivatives/api/v3/orderbook?symbol={symbol}  -> top of book
      - GET /derivatives/api/v3/tickers?symbol={symbol}    -> last price, mark, etc.

    WebSocket:
      - wss://futures.kraken.com/ws/v1
      - Subscribe: {"event":"subscribe","feed":"trade","product_ids":[symbol]}
      - Trade msg: {feed:"trade", product_id, side, qty, price, time (ms), seq, uid, type}
    """

    def __init__(self, symbol):
        self.symbol = symbol
        self.session = requests.Session()
        self.trades = deque(maxlen=200000)        # raw trade buffer (TS, price, qty, side)
        self.last_trade = None
        self.ws = None
        self.ws_thread = None
        self.ws_connected = False
        self.ws_stop = threading.Event()
        self._last_1m_fetch = 0.0
        self._cached_1m = []
        self._last_ob_fetch = 0.0
        self._cached_ob = None

    # ---------- REST ----------
    def get_candles_1m(self, limit=500):
        """Historical 1m candles from Kraken Futures REST. Cached for 30s."""
        now = time.time()
        if now - self._last_1m_fetch < 30.0 and self._cached_1m:
            return self._cached_1m[-limit:]
        url = f"{KRAKEN_FUTURES_REST}{KRAKEN_FUTURES_REST_CHARTS_PREFIX}/trade/{self.symbol}/1m"
        try:
            r = self.session.get(url, timeout=10)
            r.raise_for_status()
            data = r.json()
            candles = []
            for c in data.get("candles", [])[-limit:]:
                try:
                    t_ms = int(c.get("time", 0))
                    t = t_ms // 1000 if t_ms > 1e12 else int(t_ms)
                    candles.append({
                        "time": t,
                        "open": float(c.get("open", 0)),
                        "high": float(c.get("high", 0)),
                        "low": float(c.get("low", 0)),
                        "close": float(c.get("close", 0)),
                        "volume": float(c.get("volume", 0) or 0),
                    })
                except (TypeError, ValueError):
                    continue
            self._cached_1m = candles
            self._last_1m_fetch = now
            return candles[-limit:]
        except Exception as e:
            print(f"  [kraken REST] /charts 1m error: {e}")
            return self._cached_1m[-limit:] if self._cached_1m else []

    def get_candles(self, resolution="1m", limit=500):
        """Generic historical candle fetch. Resolution: 1m, 5m, 15m, 30m, 1h, ..."""
        url = f"{KRAKEN_FUTURES_REST}{KRAKEN_FUTURES_REST_CHARTS_PREFIX}/trade/{self.symbol}/{resolution}"
        try:
            r = self.session.get(url, timeout=10)
            r.raise_for_status()
            data = r.json()
            candles = []
            for c in data.get("candles", [])[-limit:]:
                try:
                    t_ms = int(c.get("time", 0))
                    t = t_ms // 1000 if t_ms > 1e12 else int(t_ms)
                    candles.append({
                        "time": t,
                        "open": float(c.get("open", 0)),
                        "high": float(c.get("high", 0)),
                        "low": float(c.get("low", 0)),
                        "close": float(c.get("close", 0)),
                        "volume": float(c.get("volume", 0) or 0),
                    })
                except (TypeError, ValueError):
                    continue
            return candles[-limit:]
        except Exception as e:
            print(f"  [kraken REST] /charts {resolution} error: {e}")
            return []

    def get_orderbook(self):
        """Top-of-book snapshot. Cached for 2s."""
        now = time.time()
        if now - self._last_ob_fetch < 2.0 and self._cached_ob is not None:
            return self._cached_ob
        url = f"{KRAKEN_FUTURES_REST}{KRAKEN_FUTURES_DERIV_PREFIX}/orderbook"
        try:
            r = self.session.get(url, params={"symbol": self.symbol}, timeout=5)
            r.raise_for_status()
            ob = r.json().get("orderBook", {})
            self._cached_ob = ob
            self._last_ob_fetch = now
            return ob
        except Exception:
            return self._cached_ob if self._cached_ob is not None else {"bids": [], "asks": []}

    def get_ticker(self):
        url = f"{KRAKEN_FUTURES_REST}{KRAKEN_FUTURES_DERIV_PREFIX}/tickers"
        try:
            r = self.session.get(url, params={"symbol": self.symbol}, timeout=5)
            r.raise_for_status()
            ts = r.json().get("tickers", [])
            return ts[0] if ts else {}
        except Exception:
            return {}

    def get_last_price(self):
        t = self.get_ticker()
        try:
            return float(t.get("last", 0))
        except Exception:
            return 0.0

    # ---------- WebSocket ----------
    def connect_websocket(self):
        if not HAVE_WS:
            print("  [kraken ws] websocket-client not installed; will poll /recent-trades instead")
            return False
        if self.ws_thread and self.ws_thread.is_alive():
            return True

        def on_open(ws):
            sub = {"event": "subscribe", "feed": "trade", "product_ids": [self.symbol]}
            ws.send(json.dumps(sub))
            self.ws_connected = True
            print(f"  [kraken ws] subscribed to trade feed for {self.symbol}")

        def on_message(ws, message):
            try:
                msg = json.loads(message)
                if msg.get("feed") == "trade" and "price" in msg:
                    t_ms = int(msg.get("time", 0))
                    t_sec = t_ms / 1000.0 if t_ms > 1e12 else float(t_ms)
                    trade = {
                        "time": float(t_sec),
                        "price": float(msg["price"]),
                        "size": float(msg.get("qty", 0)),
                        "side": msg.get("side", "buy"),
                    }
                    self.trades.append(trade)
                    self.last_trade = trade
            except Exception:
                pass

        def on_error(ws, error):
            self.ws_connected = False
            print(f"  [kraken ws] error: {error}")

        def on_close(ws, *args):
            self.ws_connected = False
            if not self.ws_stop.is_set():
                print(f"  [kraken ws] closed; reconnecting in {ARGS.ws_reconnect_sec}s...")
                time.sleep(ARGS.ws_reconnect_sec)
                if not self.ws_stop.is_set():
                    self.connect_websocket()

        self.ws_stop.clear()
        self.ws = websocket.WebSocketApp(
            KRAKEN_FUTURES_WS,
            on_open=on_open,
            on_message=on_message,
            on_error=on_error,
            on_close=on_close,
        )
        self.ws_thread = threading.Thread(target=self.ws.run_forever, daemon=True)
        self.ws_thread.start()
        return True

    def disconnect_websocket(self):
        self.ws_stop.set()
        if self.ws:
            try:
                self.ws.close()
            except Exception:
                pass

    def poll_recent_trades_rest(self):
        """Fallback when WebSocket is unavailable: poll Kraken recent-trades REST.
        Note: Kraken Futures doesn't expose a public recent-trades REST endpoint
        in v3, so we use the ticker's last price as a synthetic trade tick.
        This is much weaker than the WS trade feed but keeps the buffer moving.
        """
        t = self.get_ticker()
        try:
            last = float(t.get("last", 0))
            ts_str = t.get("lastTime", "")
            if last > 0 and ts_str:
                # Parse ISO 8601 timestamp
                dt = datetime.datetime.fromisoformat(
                    ts_str.replace("Z", "+00:00")).timestamp()
                # Side unknown — infer from last vs mark
                mark = float(t.get("markPrice", last))
                side = "buy" if last >= mark else "sell"
                size = float(t.get("lastSize", 0.001) or 0.001)
                trade = {"time": float(dt), "price": last, "size": size, "side": side}
                self.trades.append(trade)
                self.last_trade = trade
        except Exception:
            pass

    # ---------- 15s aggregation ----------
    def aggregate_15s(self, total_bars=500):
        """Aggregate buffered trades into 15-second candles aligned to a 15s grid.
        Returns list of candles sorted by time. Missing buckets are forward-filled
        with zero volume and the previous close."""
        if len(self.trades) < 2:
            return []
        now = time.time()
        cutoff = now - (total_bars * 15 + 60)
        trades = [t for t in self.trades if t["time"] >= cutoff]
        if not trades:
            return []

        buckets = {}
        for t in trades:
            b = int(t["time"] // 15) * 15
            if b not in buckets:
                buckets[b] = {
                    "time": b,
                    "open": t["price"], "high": t["price"],
                    "low": t["price"], "close": t["price"],
                    "volume": t["size"],
                    "buy_vol": t["size"] if t["side"] == "buy" else 0.0,
                    "sell_vol": t["size"] if t["side"] == "sell" else 0.0,
                }
            else:
                c = buckets[b]
                c["high"] = max(c["high"], t["price"])
                c["low"] = min(c["low"], t["price"])
                c["close"] = t["price"]
                c["volume"] += t["size"]
                if t["side"] == "buy":
                    c["buy_vol"] += t["size"]
                else:
                    c["sell_vol"] += t["size"]

        sorted_b = sorted(buckets.keys())
        if not sorted_b:
            return []
        out = []
        current = sorted_b[0]
        end = sorted_b[-1]
        last_close = buckets[current]["close"]
        while current <= end:
            if current in buckets:
                out.append(buckets[current])
                last_close = buckets[current]["close"]
            else:
                out.append({
                    "time": current, "open": last_close, "high": last_close,
                    "low": last_close, "close": last_close,
                    "volume": 0.0, "buy_vol": 0.0, "sell_vol": 0.0,
                })
            current += 15
        # Drop the most recent (incomplete) bucket
        if out and (now - out[-1]["time"]) < 15:
            out = out[:-1]
        return out[-total_bars:]


# ============================================================================
# DATA FETCHERS (Kraken-based, with synthetic fallback)
# ============================================================================
def resample_1m_to_15s(candles_1m, factor=4):
    """Linearly interpolate 1m closes to 15s resolution (fallback for FFT warmup
    when no native 15s history is available)."""
    if not candles_1m:
        return []
    out = []
    for i, c in enumerate(candles_1m):
        base_time = c["time"]
        next_close = candles_1m[i + 1]["close"] if i + 1 < len(candles_1m) else c["close"]
        # Distribute the 1m volume evenly across the 4 sub-bars
        vol_per = c["volume"] / factor if factor > 0 else c["volume"]
        for j in range(factor):
            t = base_time + j * 15
            alpha = j / factor
            interp_close = c["close"] * (1 - alpha) + next_close * alpha
            interp_open = c["open"] if j == 0 else (c["close"] * (1 - (j - 1) / factor) + next_close * ((j - 1) / factor))
            out.append({
                "time": t,
                "open": interp_open,
                "high": max(c["high"], interp_close),
                "low": min(c["low"], interp_close),
                "close": interp_close,
                "volume": vol_per,
                "buy_vol": 0.0,
                "sell_vol": 0.0,
                "synthetic": True,
            })
    return out


def fetch_1m_candles(kraken, total):
    """Historical 1m candles via Kraken Futures REST."""
    candles = kraken.get_candles_1m(limit=total + 20)
    return candles[-total:] if candles else []


def fetch_15s_candles(kraken, total):
    """15s candles: native (from WS trade buffer) where available, padded with
    resampled 1m candles so the FFT window is always full."""
    native = kraken.aggregate_15s(total_bars=total)
    if len(native) >= total:
        return native[-total:]
    # Not enough native 15s data — pad with resampled 1m
    candles_1m = kraken.get_candles_1m(limit=max(total // 4 + 20, 150))
    resampled = resample_1m_to_15s(candles_1m)
    if not resampled:
        return native[-total:] if native else []
    if not native:
        return resampled[-total:]
    # Merge: keep resampled bars older than the oldest native bar; use native
    # bars for everything else; append any native bars newer than resampled.
    oldest_native_time = min(c["time"] for c in native)
    max_resampled_time = max(c["time"] for c in resampled)
    merged = [c for c in resampled if c["time"] < oldest_native_time]
    # Add a single bridging bar if there's a gap
    if merged and merged[-1]["time"] + 15 < oldest_native_time:
        # Forward fill from merged[-1].close to native[0].open
        gap_start = merged[-1]["time"] + 15
        gap_end = oldest_native_time - 15
        cur = gap_start
        last_close = merged[-1]["close"]
        while cur <= gap_end:
            merged.append({
                "time": cur, "open": last_close, "high": last_close,
                "low": last_close, "close": last_close,
                "volume": 0.0, "buy_vol": 0.0, "sell_vol": 0.0,
                "synthetic": True,
            })
            cur += 15
    # Add native bars (sorted)
    merged.extend(sorted(native, key=lambda x: x["time"]))
    # Also include any resampled bars newer than the newest native (rare)
    if max_resampled_time > max(c["time"] for c in native):
        for c in resampled:
            if c["time"] > max(n["time"] for n in native):
                merged.append(c)
    return merged[-total:]


def synthetic_candles(n, start_price=100.0, vol=0.001, drift=0.0, seed=42, period_sec=1):
    """Generate synthetic OHLC with a random walk + slow + fast sine cycles."""
    rng = np.random.default_rng(seed)
    prices = [start_price]
    for i in range(n - 1):
        ret = rng.normal(drift, vol) + 0.0008 * math.sin(i / 25.0) + 0.0005 * math.sin(i / 7.0)
        prices.append(prices[-1] * (1.0 + ret))
    candles = []
    base_time = int(time.time()) - n * period_sec
    for i, p in enumerate(prices):
        o = p
        c = p * (1.0 + rng.normal(0, vol * 0.3))
        h = max(o, c) * (1.0 + abs(rng.normal(0, vol * 0.1)))
        l = min(o, c) * (1.0 - abs(rng.normal(0, vol * 0.1)))
        v = rng.uniform(0.5, 2.0)
        buy_v = v * (0.5 + rng.uniform(-0.2, 0.2))
        candles.append({"time": base_time + i * period_sec,
                        "open": float(o), "high": float(h), "low": float(l),
                        "close": float(c), "volume": float(v),
                        "buy_vol": float(buy_v), "sell_vol": float(v - buy_v)})
    return candles


# ============================================================================
# 1m BACKUP ANALYZER (argmin vs argmax of last 500 1m bars)
# ============================================================================
def analyze_1m_backup(candles_1m, ext_max_age=None):
    """Global argmin vs argmax of last 500 1m closes.
    LL (argmin) more recent than HH (argmax) -> UP cycle + LONG bias.
    HH (argmax) more recent than LL (argmin) -> DROP cycle + SHORT bias.
    """
    if not candles_1m or len(candles_1m) < 50:
        return None
    window = candles_1m[-500:]
    closes = np.array([c["close"] for c in window], dtype=float)
    n = len(closes)
    argmin_idx = int(np.argmin(closes))
    argmax_idx = int(np.argmax(closes))
    bars_ago_min = n - 1 - argmin_idx
    bars_ago_max = n - 1 - argmax_idx

    if ext_max_age is not None:
        latest_ago = min(bars_ago_min, bars_ago_max)
        if latest_ago > ext_max_age:
            return None

    if bars_ago_min < bars_ago_max:
        direction = "long"
    elif bars_ago_max < bars_ago_min:
        direction = "short"
    else:
        return None

    strength = abs(argmin_idx - argmax_idx) / max(1, n - 1)

    try:
        ts_min = datetime.datetime.fromtimestamp(
            window[argmin_idx]["time"], datetime.timezone.utc).strftime("%H:%M UTC")
        ts_max = datetime.datetime.fromtimestamp(
            window[argmax_idx]["time"], datetime.timezone.utc).strftime("%H:%M UTC")
    except Exception:
        ts_min = ts_max = "N/A"

    return {
        "direction": direction,
        "strength": float(strength),
        "argmin_idx": argmin_idx,
        "argmax_idx": argmax_idx,
        "bars_ago_min": bars_ago_min,
        "bars_ago_max": bars_ago_max,
        "cycle_low": float(closes[argmin_idx]),
        "cycle_high": float(closes[argmax_idx]),
        "window_len": n,
        "ts_min": ts_min,
        "ts_max": ts_max,
    }


# ============================================================================
# 15s FFT ANALYZER + COSINE CIRCUIT
# ============================================================================
def analyze_15s_fft(candles_15s, top_bins=4, horizon=20):
    """FFT of last 500 detrended 15s log-prices.
    Per-bin contribution at LL and HH positions:
        contrib(k, t) = spectrum[k] * exp(2*pi*i*k*t/N) / N
    LL frequency  = bin with most-negative real(contrib) at LL position
    HH frequency  = bin with most-positive real(contrib) at HH position
    Strongest bins summed into a complex cosine-circuit signal whose phase
    gives cos(phi), an I/Q unit-circle pair, and a 5-minute price forecast.
    """
    if not candles_15s or len(candles_15s) < 64:
        return None

    window = candles_15s[-500:]
    closes = np.array([c["close"] for c in window], dtype=float)
    n = len(closes)

    log_p = np.log(closes)
    mean_log = float(np.mean(log_p))
    log_dev = log_p - mean_log

    w = np.hanning(n)
    signal = log_dev * w

    spectrum = fft(signal)
    freqs = fftfreq(n)

    argmin_idx = int(np.argmin(closes))
    argmax_idx = int(np.argmax(closes))

    k_arr = np.arange(n)
    contrib_at_LL = spectrum * np.exp(2j * np.pi * k_arr * argmin_idx / n) / n
    contrib_at_HH = spectrum * np.exp(2j * np.pi * k_arr * argmax_idx / n) / n
    real_at_LL = np.real(contrib_at_LL).copy()
    real_at_HH = np.real(contrib_at_HH).copy()
    real_at_LL[0] = 0.0
    real_at_HH[0] = 0.0

    ll_bin = int(np.argmin(real_at_LL))
    ll_strength = float(real_at_LL[ll_bin])
    hh_bin = int(np.argmax(real_at_HH))
    hh_strength = float(real_at_HH[hh_bin])

    magnitudes = np.abs(spectrum).copy()
    magnitudes[0] = 0.0
    top_bins_idx = np.argsort(magnitudes)[-top_bins:]

    t_arr = np.arange(n)
    complex_signal = np.zeros(n, dtype=complex)
    for k_idx in top_bins_idx:
        complex_signal += spectrum[k_idx] * np.exp(2j * np.pi * k_idx * t_arr / n) / n

    current_complex = complex_signal[-1]
    phase = float(np.angle(current_complex))
    cos_phi = float(np.cos(phase))
    i_comp = float(np.real(current_complex))
    q_comp = float(np.imag(current_complex))

    future_t = np.arange(n, n + horizon)
    forecast_complex = np.zeros(horizon, dtype=complex)
    for k_idx in top_bins_idx:
        forecast_complex += spectrum[k_idx] * np.exp(2j * np.pi * k_idx * future_t / n) / n

    forecast_log = mean_log + np.real(forecast_complex)
    forecast_prices = np.exp(forecast_log)
    if forecast_prices[0] > 0:
        scale = closes[-1] / forecast_prices[0]
        forecast_prices = forecast_prices * scale

    forecast_peak = float(np.max(forecast_prices))
    forecast_trough = float(np.min(forecast_prices))
    forecast_price_end = float(forecast_prices[-1])
    last_close = float(closes[-1])

    if forecast_price_end > last_close:
        forecast_direction = "long"
    elif forecast_price_end < last_close:
        forecast_direction = "short"
    else:
        forecast_direction = None

    if -math.pi / 2 <= phase < 0:
        phase_zone = "bottom"
    elif 0 <= phase < math.pi / 2:
        phase_zone = "rise"
    elif math.pi / 2 <= phase <= math.pi:
        phase_zone = "top"
    else:
        phase_zone = "fall"

    def phase_agrees(direction):
        if direction == "long":
            return phase_zone in ("bottom", "rise")
        return phase_zone in ("top", "fall")

    return {
        "n": n,
        "argmin_idx_15s": argmin_idx,
        "argmax_idx_15s": argmax_idx,
        "ll_bin": ll_bin,
        "ll_strength": ll_strength,
        "hh_bin": hh_bin,
        "hh_strength": hh_strength,
        "ll_freq": float(freqs[ll_bin]),
        "hh_freq": float(freqs[hh_bin]),
        "top_bins": top_bins_idx.tolist(),
        "phase": phase,
        "cos_phi": cos_phi,
        "i_comp": i_comp,
        "q_comp": q_comp,
        "phase_zone": phase_zone,
        "forecast_prices": forecast_prices.tolist(),
        "forecast_peak": forecast_peak,
        "forecast_trough": forecast_trough,
        "forecast_price_end": forecast_price_end,
        "forecast_direction": forecast_direction,
        "forecast_horizon": horizon,
        "phase_agrees": phase_agrees,
        "last_close": last_close,
        "spectrum": spectrum,
        "freqs": freqs,
        "closes": closes.tolist(),
    }


# ============================================================================
# VOLUME CONFIRMATION (uses native buy_vol/sell_vol when available)
# ============================================================================
def confirm_volume(candles, direction, lookback=20):
    """Taker-buy delta must agree with direction; unusual volume OR fresh
    3-bar flow reversal also confirms. Uses buy_vol/sell_vol from trade-side
    data when present (Kraken WS), else falls back to close>=open heuristic.
    """
    if not candles or len(candles) < lookback:
        return False, {"reason": "insufficient_data"}

    recent = candles[-lookback:]
    has_side = all("buy_vol" in c and "sell_vol" in c for c in recent)

    if has_side:
        buy_vol = sum(c["buy_vol"] for c in recent)
        sell_vol = sum(c["sell_vol"] for c in recent)
    else:
        buy_vol = sum(c["volume"] for c in recent if c["close"] >= c["open"])
        sell_vol = sum(c["volume"] for c in recent if c["close"] < c["open"])

    total_vol = buy_vol + sell_vol
    delta = buy_vol - sell_vol

    if total_vol == 0:
        return False, {"reason": "zero_volume"}

    direction_ok = (delta > 0 and direction == "long") or \
                   (delta < 0 and direction == "short")
    if not direction_ok:
        return False, {
            "reason": "delta_mismatch",
            "delta": float(delta),
            "buy_vol": float(buy_vol),
            "sell_vol": float(sell_vol),
            "side_native": has_side,
        }

    vols = np.array([c["volume"] for c in recent], dtype=float)
    current_vol = float(vols[-1])
    mean_vol = float(np.mean(vols[:-1])) if len(vols) >= 2 else 0.0
    unusual = bool(current_vol > 1.5 * mean_vol) if mean_vol > 0 else False

    deltas = []
    for i in range(-3, 0):
        c = recent[i]
        if has_side:
            d = c.get("buy_vol", 0) - c.get("sell_vol", 0)
        else:
            d = c["volume"] if c["close"] >= c["open"] else -c["volume"]
        deltas.append(d)

    reversal = False
    if len(deltas) >= 3:
        if direction == "long" and deltas[0] < 0 and deltas[1] < 0 and deltas[2] > 0:
            reversal = True
        elif direction == "short" and deltas[0] > 0 and deltas[1] > 0 and deltas[2] < 0:
            reversal = True

    confirmed = bool(unusual or reversal)

    return confirmed, {
        "delta": float(delta),
        "buy_vol": float(buy_vol),
        "sell_vol": float(sell_vol),
        "current_vol": current_vol,
        "mean_vol": mean_vol,
        "unusual": unusual,
        "reversal": reversal,
        "confirmed": confirmed,
        "side_native": has_side,
    }


# ============================================================================
# ATR / SWING STRUCTURE
# ============================================================================
def compute_atr(candles, period=14):
    if len(candles) < period + 1:
        return 0.0
    trs = []
    for i in range(-period, 0):
        c = candles[i]
        pc = candles[i - 1]
        tr = max(
            c["high"] - c["low"],
            abs(c["high"] - pc["close"]),
            abs(c["low"] - pc["close"]),
        )
        trs.append(tr)
    return float(np.mean(trs))


def compute_swing_extremes(candles, lookback=20):
    if len(candles) < lookback:
        return None, None
    recent = candles[-lookback:]
    return float(max(c["high"] for c in recent)), float(min(c["low"] for c in recent))


# ============================================================================
# NEW FEATURES (Hurst, multi-window phase, Kraken OB imbalance, maker-fill, meta-label)
# ============================================================================
def compute_hurst(prices, max_lag=20):
    prices = np.asarray(prices, dtype=float)
    if len(prices) < max_lag * 2:
        return 0.5
    tau = []
    for lag in range(2, max_lag):
        if lag >= len(prices):
            break
        diff = np.subtract(prices[lag:], prices[:-lag])
        if len(diff) == 0:
            continue
        std = float(np.std(diff))
        if std > 0:
            tau.append((lag, std))
    if len(tau) < 3:
        return 0.5
    log_lags = np.log([l for l, _ in tau])
    log_tau = np.log([t for _, t in tau])
    poly = np.polyfit(log_lags, log_tau, 1)
    return float(np.clip(poly[0], 0.0, 1.0))


def multi_window_phase(candles_15s, windows=(100, 250, 500)):
    phases = []
    for w in windows:
        if len(candles_15s) >= w:
            sub = candles_15s[-w:]
            res = analyze_15s_fft(sub, top_bins=4, horizon=20)
            if res:
                phases.append(res["phase"])
    if len(phases) < 2:
        return 0.0, False, phases
    R = float(np.abs(np.mean(np.exp(1j * np.array(phases)))))
    return R, R > 0.7, phases


def order_book_imbalance_kraken(kraken):
    try:
        ob = kraken.get_orderbook()
        bids = ob.get("bids", [])[:10]
        asks = ob.get("asks", [])[:10]
        # Format: [[price, size], ...]
        bid_vol = sum(float(b[1]) for b in bids if len(b) >= 2)
        ask_vol = sum(float(a[1]) for a in asks if len(a) >= 2)
        total = bid_vol + ask_vol
        if total == 0:
            return 0.0
        return float((bid_vol - ask_vol) / total)
    except Exception:
        return 0.0


def maker_fill_probability(spread_bps, volatility):
    if spread_bps <= 0 or volatility <= 0:
        return 0.5
    p = math.exp(-spread_bps / 10.0) * (1.0 - min(0.5, volatility))
    return float(max(0.1, min(0.95, p)))


def meta_label(primary_prob, ml_prob, w_primary=0.6, w_ml=0.4):
    return float(w_primary * primary_prob + w_ml * ml_prob)


# ============================================================================
# DYNAMIC TP/SL + COST GATES
# ============================================================================
def calculate_dynamic_tp_sl(entry_price, direction, atr, swing_high, swing_low,
                            forecast_peak, forecast_trough,
                            fee_per_side, leverage,
                            payoff_min=1.5, payoff_after_fees_min=1.2,
                            atr_mult_sl=1.5, atr_mult_tp=2.0):
    if atr <= 0 or swing_high is None or swing_low is None:
        return False, {"reason": "missing_inputs"}

    if direction == "long":
        forecast_adverse = entry_price - forecast_trough
        atr_stop_dist = atr_mult_sl * atr
        swing_stop_dist = entry_price - swing_low
        sl_dist = max(forecast_adverse, atr_stop_dist, swing_stop_dist)
        sl_price = entry_price - sl_dist
        tp_forecast_dist = forecast_peak - entry_price
        tp_atr_dist = atr_mult_tp * atr
        tp_dist = min(tp_forecast_dist, max(tp_atr_dist, sl_dist * payoff_min))
        tp_price = entry_price + tp_dist
    else:
        forecast_adverse = forecast_peak - entry_price
        atr_stop_dist = atr_mult_sl * atr
        swing_stop_dist = swing_high - entry_price
        sl_dist = max(forecast_adverse, atr_stop_dist, swing_stop_dist)
        sl_price = entry_price + sl_dist
        tp_forecast_dist = entry_price - forecast_trough
        tp_atr_dist = atr_mult_tp * atr
        tp_dist = min(tp_forecast_dist, max(tp_atr_dist, sl_dist * payoff_min))
        tp_price = entry_price - tp_dist

    if sl_dist <= 0 or tp_dist <= 0:
        return False, {"reason": "invalid_distances",
                       "sl_dist": float(sl_dist), "tp_dist": float(tp_dist)}

    payoff_ratio = tp_dist / sl_dist
    tp_roe_gross = (tp_dist / entry_price) * leverage * 100.0
    sl_roe_gross = (sl_dist / entry_price) * leverage * 100.0
    rt_fee_roe = 2.0 * fee_per_side * leverage * 100.0
    tp_roe_net = tp_roe_gross - rt_fee_roe
    sl_roe_net = -sl_roe_gross - rt_fee_roe
    payoff_after_fees = abs(tp_roe_net) / abs(sl_roe_net) if sl_roe_net != 0 else 0.0
    denom = abs(tp_roe_net) + abs(sl_roe_net)
    p_be = abs(sl_roe_net) / denom if denom > 0 else 1.0

    accepted = (payoff_ratio >= payoff_min) and (payoff_after_fees >= payoff_after_fees_min)

    return accepted, {
        "sl_price": float(sl_price),
        "tp_price": float(tp_price),
        "sl_dist": float(sl_dist),
        "tp_dist": float(tp_dist),
        "payoff_ratio": float(payoff_ratio),
        "tp_roe_gross": float(tp_roe_gross),
        "sl_roe_gross": float(sl_roe_gross),
        "rt_fee_roe": float(rt_fee_roe),
        "tp_roe_net": float(tp_roe_net),
        "sl_roe_net": float(sl_roe_net),
        "payoff_after_fees": float(payoff_after_fees),
        "break_even_prob": float(p_be),
    }


# ============================================================================
# ONLINE LOGISTIC ML MODEL (custom SGD; sklearn-free fallback)
# ============================================================================
class OnlineLogistic:
    def __init__(self, n_features=N_FEATURES, lr=0.05, l2=1e-3):
        self.n_features = n_features
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.lr = lr
        self.l2 = l2
        self.n_seen = 0

    def _sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    def predict_proba(self, X):
        X = np.atleast_2d(X)
        if X.shape[1] != self.n_features:
            return np.full(X.shape[0], 0.5)
        z = X @ self.w + self.b
        return self._sigmoid(z)

    def partial_fit(self, X, y):
        X = np.atleast_2d(X)
        if X.shape[1] != self.n_features:
            return
        for xi, yi in zip(X, y):
            p = self._sigmoid(float(xi @ self.w) + self.b)
            err = p - float(yi)
            self.w -= self.lr * (err * xi + self.l2 * self.w)
            self.b -= self.lr * err
            self.n_seen += 1

    def save(self, path):
        try:
            np.savez(path, w=self.w, b=np.array(self.b), n_seen=np.array(self.n_seen))
        except Exception:
            pass

    def load(self, path):
        if os.path.exists(path):
            try:
                d = np.load(path)
                if d["w"].shape[0] == self.n_features:
                    self.w = d["w"]
                    self.b = float(d["b"])
                    self.n_seen = int(d["n_seen"])
                    return True
            except Exception:
                pass
        return False


# ============================================================================
# OPTIONAL GBDT MODEL (LightGBM preferred, sklearn GBC fallback)
# ============================================================================
class GBDTModel:
    def __init__(self, n_features=N_FEATURES):
        self.n_features = n_features
        self.model = None
        self.X_buf = []
        self.y_buf = []
        self.refit_every = 50
        self.since_refit = 0
        self._sk_cls = None
        if HAVE_LGB:
            pass
        elif HAVE_SKLEARN:
            try:
                from sklearn.ensemble import GradientBoostingClassifier
                self._sk_cls = GradientBoostingClassifier
            except Exception:
                self._sk_cls = None

    def predict_proba(self, X):
        X = np.atleast_2d(X)
        if self.model is None or X.shape[1] != self.n_features:
            return np.full(X.shape[0], 0.5)
        try:
            p = self.model.predict_proba(X)
            if p.ndim == 2 and p.shape[1] == 2:
                return p[:, 1]
            return np.full(X.shape[0], 0.5)
        except Exception:
            return np.full(X.shape[0], 0.5)

    def partial_fit(self, X, y):
        X = np.atleast_2d(X)
        if X.shape[1] != self.n_features:
            return
        for xi, yi in zip(X, y):
            self.X_buf.append(xi.tolist())
            self.y_buf.append(int(yi))
        self.since_refit += len(y)
        if self.since_refit >= self.refit_every and len(set(self.y_buf)) >= 2 \
                and len(self.y_buf) >= 50:
            self._refit()
            self.since_refit = 0

    def _refit(self):
        X = np.array(self.X_buf[-2000:], dtype=float)
        y = np.array(self.y_buf[-2000:], dtype=int)
        if len(set(y.tolist())) < 2:
            return
        try:
            if HAVE_LGB:
                self.model = lgb.LGBMClassifier(
                    n_estimators=50, max_depth=3, verbose=-1, min_child_samples=5)
                self.model.fit(X, y)
            elif self._sk_cls is not None:
                self.model = self._sk_cls(n_estimators=50, max_depth=3)
                self.model.fit(X, y)
        except Exception as e:
            print(f"  [gbdt] refit error: {e}")


# ============================================================================
# SHADOW ENGINE
# ============================================================================
class ShadowEngine:
    def __init__(self, max_trades=2000, min_for_expectancy=20):
        self.trades = deque(maxlen=max_trades)
        self.min_for_expectancy = min_for_expectancy
        self.pending = []

    def open_shadow(self, entry_price, direction, ts, features, tp_price, sl_price, time_stop_sec):
        sid = len(self.trades) + len(self.pending) + 1
        self.pending.append({
            "id": sid,
            "entry_price": float(entry_price),
            "direction": direction,
            "entry_ts": float(ts),
            "features": features,
            "tp_price": float(tp_price),
            "sl_price": float(sl_price),
            "time_stop_sec": float(time_stop_sec),
        })
        return sid

    def update_shadows(self, current_price, now_ts):
        closed = []
        still_open = []
        for t in self.pending:
            age = now_ts - t["entry_ts"]
            hit_tp = (t["direction"] == "long" and current_price >= t["tp_price"]) or \
                     (t["direction"] == "short" and current_price <= t["tp_price"])
            hit_sl = (t["direction"] == "long" and current_price <= t["sl_price"]) or \
                     (t["direction"] == "short" and current_price >= t["sl_price"])
            hit_time = age >= t["time_stop_sec"]
            if hit_tp or hit_sl or hit_time:
                reason = "TP" if hit_tp else ("SL" if hit_sl else "TIME")
                if t["direction"] == "long":
                    pnl_pct = (current_price - t["entry_price"]) / t["entry_price"]
                else:
                    pnl_pct = (t["entry_price"] - current_price) / t["entry_price"]
                t["exit_price"] = float(current_price)
                t["exit_ts"] = float(now_ts)
                t["reason"] = reason
                t["pnl_pct"] = float(pnl_pct)
                t["win"] = pnl_pct > 0
                self.trades.append(t)
                closed.append(t)
            else:
                still_open.append(t)
        self.pending = still_open
        return closed

    def expectancy(self, recent=None):
        if len(self.trades) < self.min_for_expectancy:
            return None
        ts = list(self.trades)
        if recent:
            ts = ts[-recent:]
        if not ts:
            return None
        return float(np.mean([t["pnl_pct"] for t in ts]))

    def win_rate(self, recent=None):
        if not self.trades:
            return 0.5
        ts = list(self.trades)
        if recent:
            ts = ts[-recent:]
        if not ts:
            return 0.5
        wins = sum(1 for t in ts if t["win"])
        return wins / len(ts)

    def save(self, path):
        try:
            with open(path, "w") as f:
                json.dump({"trades": list(self.trades)[-500:]}, f)
        except Exception:
            pass

    def load(self, path):
        try:
            if os.path.exists(path):
                with open(path, "r") as f:
                    d = json.load(f)
                for t in d.get("trades", []):
                    self.trades.append(t)
                return True
        except Exception:
            pass
        return False


# ============================================================================
# FORECAST SKILL TRACKER
# ============================================================================
class ForecastSkill:
    def __init__(self, max_obs=200):
        self.obs = deque(maxlen=max_obs)

    def record(self, forecast_price, entry_price, actual_price):
        if entry_price <= 0:
            return
        f_chg = (forecast_price - entry_price) / entry_price
        a_chg = (actual_price - entry_price) / entry_price
        self.obs.append((float(f_chg), float(a_chg)))

    def sign_accuracy(self):
        if len(self.obs) < 10:
            return 0.5
        correct = sum(1 for f, a in self.obs if (f > 0) == (a > 0))
        return correct / len(self.obs)

    def mae(self):
        if not self.obs:
            return 0.0
        return float(np.mean([abs(f - a) for f, a in self.obs]))


# ============================================================================
# SIGNAL ENGINE (orchestrator)
# ============================================================================
class SignalEngine:
    def __init__(self, args, kraken=None):
        self.args = args
        self.kraken = kraken
        self.shadow = ShadowEngine(max_trades=2000, min_for_expectancy=20)
        self.forecast_skill = ForecastSkill(max_obs=200)

        if args.ml == "logistic":
            self.ml = OnlineLogistic(n_features=N_FEATURES, lr=0.05, l2=1e-3)
            self.ml.load(ML_MODEL_FILE)
        elif args.ml == "gbdt":
            self.ml = GBDTModel(n_features=N_FEATURES)
        else:
            self.ml = None

        self.last_forecast = None
        self.last_forecast_entry_price = None
        self.last_forecast_ts = None

        self.n_signals = 0
        self.n_taken = 0
        self.n_rejected_cost = 0
        self.n_rejected_ml = 0
        self.n_rejected_shadow = 0
        self.n_rejected_phase = 0
        self.n_rejected_vol = 0

    def _build_features(self, fft_res, backup_1m, vol_info, atr, swing_high, swing_low,
                        ob_imbalance, hurst, phase_agreement):
        if fft_res is None or backup_1m is None:
            return None
        last = fft_res["last_close"]
        f = np.array([
            fft_res["cos_phi"],
            fft_res["i_comp"],
            fft_res["q_comp"],
            fft_res["ll_strength"],
            fft_res["hh_strength"],
            backup_1m["strength"],
            float(vol_info.get("delta", 0.0)),
            float(atr) / last if last > 0 else 0.0,
            float(ob_imbalance),
            float(hurst),
            float(phase_agreement),
            float(fft_res["forecast_price_end"] / last - 1.0) if last > 0 else 0.0,
        ], dtype=float)
        f = np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
        if f.shape[0] != N_FEATURES:
            return None
        return f

    def evaluate(self, candles_15s, candles_1m):
        backup_1m = analyze_1m_backup(candles_1m, ext_max_age=self.args.ext_max_age)
        if backup_1m is None:
            return {"bias": None, "reason": "1m_backup_rejected"}

        fft_res = analyze_15s_fft(candles_15s, top_bins=self.args.top_bins, horizon=self.args.horizon)
        if fft_res is None:
            return {"bias": None, "reason": "fft_insufficient_data"}

        direction = backup_1m["direction"]
        phase_ok = fft_res["phase_agrees"](direction)
        mw_agreement, mw_agree, _ = multi_window_phase(candles_15s)
        vol_ok, vol_info = confirm_volume(candles_15s, direction)
        atr = compute_atr(candles_15s, period=14)
        swing_high, swing_low = compute_swing_extremes(candles_15s, lookback=20)

        if self.kraken is not None:
            try:
                ob_imb = order_book_imbalance_kraken(self.kraken)
            except Exception:
                ob_imb = 0.0
        else:
            ob_imb = 0.0

        closes_15s = [c["close"] for c in candles_15s[-500:]]
        hurst = compute_hurst(closes_15s)

        features = self._build_features(fft_res, backup_1m, vol_info, atr, swing_high,
                                        swing_low, ob_imb, hurst, mw_agreement)

        last_price = fft_res["last_close"]
        cost_ok, cost_metrics = calculate_dynamic_tp_sl(
            entry_price=last_price,
            direction=direction,
            atr=atr,
            swing_high=swing_high,
            swing_low=swing_low,
            forecast_peak=fft_res["forecast_peak"],
            forecast_trough=fft_res["forecast_trough"],
            fee_per_side=self.args.fee_per_side,
            leverage=self.args.leverage,
            payoff_min=self.args.payoff_min,
            payoff_after_fees_min=self.args.payoff_after_fees_min,
        )

        if self.ml is not None and features is not None:
            ml_prob = float(self.ml.predict_proba(features.reshape(1, -1))[0])
        else:
            ml_prob = 0.5

        primary_prob = 0.5
        if phase_ok:
            primary_prob += 0.10
        if vol_ok:
            primary_prob += 0.10
        if vol_info.get("confirmed"):
            primary_prob += 0.05
        if ob_imb * (1 if direction == "long" else -1) > 0.10:
            primary_prob += 0.05
        if mw_agree:
            primary_prob += 0.05
        if hurst < 0.4:
            if fft_res["phase_zone"] in ("bottom", "top"):
                primary_prob += 0.05
        elif hurst > 0.6:
            if direction == "long" and fft_res["phase_zone"] == "rise":
                primary_prob += 0.05
            if direction == "short" and fft_res["phase_zone"] == "fall":
                primary_prob += 0.05
        primary_prob = float(np.clip(primary_prob, 0.05, 0.95))

        meta_prob = meta_label(primary_prob, ml_prob)
        p_be = cost_metrics.get("break_even_prob", 1.0) if cost_ok else 1.0
        shadow_exp = self.shadow.expectancy(recent=50)
        shadow_ok = (shadow_exp is None) or (shadow_exp > 0.0)

        gates = {
            "cost_ok": bool(cost_ok),
            "phase_ok": bool(phase_ok),
            "vol_ok": bool(vol_ok),
            "ml_ok": bool(ml_prob > p_be),
            "meta_ok": bool(meta_prob > p_be),
            "shadow_ok": bool(shadow_ok),
        }

        take_trade = all(gates.values())

        self.n_signals += 1
        if take_trade:
            self.n_taken += 1
        elif not cost_ok:
            self.n_rejected_cost += 1
        elif not phase_ok:
            self.n_rejected_phase += 1
        elif not vol_ok:
            self.n_rejected_vol += 1
        elif not (ml_prob > p_be):
            self.n_rejected_ml += 1
        elif not shadow_ok:
            self.n_rejected_shadow += 1

        if features is not None and cost_ok:
            self.shadow.open_shadow(
                entry_price=last_price,
                direction=direction,
                ts=time.time(),
                features=features.tolist(),
                tp_price=cost_metrics["tp_price"],
                sl_price=cost_metrics["sl_price"],
                time_stop_sec=self.args.time_stop_sec,
            )

        if self.last_forecast is not None and self.last_forecast_entry_price is not None \
                and self.last_forecast_ts is not None:
            if time.time() - self.last_forecast_ts >= self.args.horizon * 15:
                self.forecast_skill.record(
                    forecast_price=self.last_forecast,
                    entry_price=self.last_forecast_entry_price,
                    actual_price=last_price,
                )
                self.last_forecast = None
                self.last_forecast_entry_price = None
                self.last_forecast_ts = None

        if fft_res["forecast_direction"] is not None:
            self.last_forecast = fft_res["forecast_price_end"]
            self.last_forecast_entry_price = last_price
            self.last_forecast_ts = time.time()

        return {
            "bias": direction,
            "take_trade": take_trade,
            "gates": gates,
            "backup_1m": backup_1m,
            "fft": {
                "phase": fft_res["phase"],
                "cos_phi": fft_res["cos_phi"],
                "i_comp": fft_res["i_comp"],
                "q_comp": fft_res["q_comp"],
                "phase_zone": fft_res["phase_zone"],
                "ll_bin": fft_res["ll_bin"],
                "ll_strength": fft_res["ll_strength"],
                "ll_freq": fft_res["ll_freq"],
                "hh_bin": fft_res["hh_bin"],
                "hh_strength": fft_res["hh_strength"],
                "hh_freq": fft_res["hh_freq"],
                "top_bins": fft_res["top_bins"],
                "forecast_peak": fft_res["forecast_peak"],
                "forecast_trough": fft_res["forecast_trough"],
                "forecast_price_end": fft_res["forecast_price_end"],
                "forecast_direction": fft_res["forecast_direction"],
                "last_close": fft_res["last_close"],
                "argmin_idx_15s": fft_res["argmin_idx_15s"],
                "argmax_idx_15s": fft_res["argmax_idx_15s"],
            },
            "vol": vol_info,
            "atr": atr,
            "swing_high": swing_high,
            "swing_low": swing_low,
            "ob_imbalance": ob_imb,
            "hurst": hurst,
            "mw_agreement": mw_agreement,
            "mw_agree": mw_agree,
            "cost": cost_metrics,
            "ml_prob": ml_prob,
            "primary_prob": primary_prob,
            "meta_prob": meta_prob,
            "break_even_prob": p_be,
            "shadow_expectancy": shadow_exp,
            "shadow_win_rate": self.shadow.win_rate(recent=50),
            "shadow_trades": len(self.shadow.trades),
            "forecast_skill": self.forecast_skill.sign_accuracy(),
            "forecast_mae": self.forecast_skill.mae(),
            "features": features.tolist() if features is not None else None,
        }

    def update_shadows(self, current_price):
        closed = self.shadow.update_shadows(current_price, time.time())
        if closed and self.ml is not None:
            X = np.array([t["features"] for t in closed if t.get("features") is not None], dtype=float)
            y = np.array([1 if t["win"] else 0 for t in closed if t.get("features") is not None], dtype=int)
            if X.shape[0] > 0 and X.shape[1] == N_FEATURES:
                self.ml.partial_fit(X, y)
                if self.args.ml == "logistic":
                    self.ml.save(ML_MODEL_FILE)
        return closed


# ============================================================================
# INSTANT BACKTEST (12-hour replay)
# ============================================================================
def instant_backtest(engine, candles_15s_full, candles_1m_full, verbose=True):
    n_bars = min(len(candles_15s_full), ARGS.backtest_bars)
    if n_bars < 500:
        if verbose:
            print(f"  [backtest] only {n_bars} bars available, need >= 500, skipping")
        return None

    if verbose:
        print(f"\n  [backtest] replaying last {n_bars} 15s bars "
              f"({n_bars * 15 / 3600:.1f} hours)...")

    t0 = time.time()
    n_signals = 0
    n_taken = 0

    candles_1m_sorted = sorted(candles_1m_full, key=lambda c: c["time"])

    for i in range(500, n_bars):
        sub_15s = candles_15s_full[:i + 1]
        end_time = sub_15s[-1]["time"]
        lo, hi = 0, len(candles_1m_sorted)
        while lo < hi:
            mid = (lo + hi) // 2
            if candles_1m_sorted[mid]["time"] <= end_time:
                lo = mid + 1
            else:
                hi = mid
        cut = lo
        sub_1m = candles_1m_sorted[:cut]
        if len(sub_1m) < 50:
            continue

        sig = engine.evaluate(sub_15s, sub_1m)
        if sig is None or sig.get("bias") is None:
            continue

        n_signals += 1
        if sig.get("take_trade"):
            n_taken += 1

        current_price = sub_15s[-1]["close"]
        engine.update_shadows(current_price)

    last_price = candles_15s_full[-1]["close"]
    engine.update_shadows(last_price)

    trades = list(engine.shadow.trades)
    wins = sum(1 for t in trades if t["win"])
    losses = len(trades) - wins
    total_pnl = sum(t["pnl_pct"] for t in trades) if trades else 0.0

    elapsed = time.time() - t0
    stats = {
        "bars_replayed": n_bars,
        "hours": n_bars * 15 / 3600.0,
        "elapsed_sec": elapsed,
        "n_signals": n_signals,
        "n_taken": n_taken,
        "n_shadow_trades": len(trades),
        "wins": wins,
        "losses": losses,
        "win_rate": wins / max(1, len(trades)),
        "total_pnl_pct": total_pnl,
        "avg_pnl_pct": total_pnl / max(1, len(trades)),
    }

    if verbose:
        print(f"  [backtest] done in {elapsed:.1f}s")
        print(f"  [backtest] signals={n_signals}  taken={n_taken}  "
              f"shadow_trades={len(trades)}")
        if trades:
            print(f"  [backtest] win_rate={stats['win_rate']*100:.1f}%  "
                  f"avg_pnl={stats['avg_pnl_pct']*100:+.3f}%  "
                  f"total_pnl={stats['total_pnl_pct']*100:+.2f}%")

    try:
        with open(BACKTEST_FILE, "w") as f:
            json.dump(stats, f, indent=2)
    except Exception:
        pass

    return stats


# ============================================================================
# STATE / JOURNALING
# ============================================================================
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
    mode = trade_result.get("mode", "PAPER")
    line = (f"{'='*60}\nMODE: {mode}\nTYPE: {trade_result.get('type', 'N/A').upper()}\n"
            f"ENTRY TIME: {trade_result.get('entry_time', 'N/A')}\n"
            f"EXIT TIME: {trade_result.get('exit_time', 'N/A')}\n"
            f"DURATION: {trade_result.get('duration', 'N/A')}\n"
            f"ENTRY PRICE: {trade_result.get('entry_price', 0):.4f}\n"
            f"EXIT PRICE: {trade_result.get('exit_price', 0):.4f}\n"
            f"PRICE CHANGE: {trade_result.get('price_change_pct', 0):+.4f}%\n"
            f"GROSS ROE: {trade_result.get('gross_roe', 0):+.2f}%\n"
            f"RT FEE: {trade_result.get('rt_fee_pct', 0):.2f}%\n"
            f"NET ROE: {trade_result.get('roe', 0):+.2f}%\n"
            f"REASON: {trade_result.get('reason', 'N/A')}\n"
            f"LEVERAGE: {ARGS.leverage}x\n"
            f"DATA: Kraken Futures {ARGS.kraken_symbol}\n"
            f"STRATEGY: 15s FFT (WS) + 1m argmin/argmax backup (REST)\n{'='*60}\n\n")
    try:
        with open(TRADES_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception as e:
        print(f"  [journal] write error: {e}")


# ============================================================================
# KUCOIN EXECUTION
# ============================================================================
def get_account_balance():
    if not KUCOIN_CONNECTED:
        return 0.0
    try:
        return float(KUCOIN_CLIENT.get_account_overview()["data"]["availableBalance"])
    except Exception:
        return 0.0


def get_kucoin_price(symbol):
    if not KUCOIN_CONNECTED:
        return 0.0
    try:
        return float(KUCOIN_CLIENT.get_ticker(symbol)["data"]["price"])
    except Exception:
        return 0.0


def get_contract_size(symbol):
    if not KUCOIN_CONNECTED:
        return 0.001
    try:
        return float(KUCOIN_CLIENT.get(f"/api/v1/contracts/{symbol}")["data"]["multiplier"])
    except Exception:
        return 0.001


def execute_entry(symbol, side, balance, price):
    try:
        contracts = max(1, int((balance * ARGS.leverage) / (price * get_contract_size(symbol))))
        resp = KUCOIN_CLIENT.place_order(symbol, side, contracts, ARGS.leverage)
        if resp.get("data", {}).get("orderId"):
            print(f"  >>> {side.upper()} PLACED: {contracts} contracts @ ~{price:.2f}")
            return True
        print(f"  [ORDER FAIL] {side.upper()} [{resp.get('code')}]: {resp.get('msg')}")
        return False
    except Exception as e:
        print(f"  [ORDER ERROR] {side.upper()}: {e}")
        return False


def get_position_info(symbol):
    empty = {"is_open": False, "roe_pct": 0.0, "entry_price": 0.0,
             "mark_price": 0.0, "side": None, "size": 0}
    if not KUCOIN_CONNECTED:
        return empty
    try:
        data = KUCOIN_CLIENT.get_position(symbol).get("data", {})
        size = float(data.get("currentQty", 0) or 0)
        if size == 0:
            return empty
        upnl = float(data.get("unrealisedPnl", 0) or 0)
        margin = float(data.get("posMargin", 0) or 0)
        return {"is_open": True, "side": "long" if size > 0 else "short",
                "entry_price": float(data.get("avgEntryPrice", 0)),
                "mark_price": float(data.get("markPrice", 0)),
                "roe_pct": (upnl / margin * 100) if margin else 0.0, "size": size}
    except Exception:
        return empty


# ============================================================================
# POSITION MANAGEMENT (BE move, trailing, TP shrink, time stop)
# ============================================================================
def manage_open_trade(entry_price, current_price, side, tp_price, sl_price,
                      time_stop_sec, entry_ts, now_ts, be_triggered, trail_atr):
    age = now_ts - entry_ts
    if age >= time_stop_sec and age >= ARGS.min_trade_sec:
        return True, "TIME_STOP", tp_price, sl_price, be_triggered

    if side == "long":
        if current_price >= tp_price:
            return True, "TAKE_PROFIT", tp_price, sl_price, be_triggered
        if current_price <= sl_price:
            return True, "STOP_LOSS", tp_price, sl_price, be_triggered
        halfway = entry_price + (tp_price - entry_price) * 0.5
        if not be_triggered and current_price >= halfway:
            sl_price = entry_price
            be_triggered = True
        if be_triggered and trail_atr > 0:
            new_sl = current_price - trail_atr
            if new_sl > sl_price:
                sl_price = new_sl
        time_factor = max(0.0, 1.0 - age / time_stop_sec)
        shrunk_tp = current_price + (tp_price - current_price) * (0.3 + 0.7 * time_factor)
        if shrunk_tp < tp_price and shrunk_tp > current_price:
            tp_price = shrunk_tp
    else:
        if current_price <= tp_price:
            return True, "TAKE_PROFIT", tp_price, sl_price, be_triggered
        if current_price >= sl_price:
            return True, "STOP_LOSS", tp_price, sl_price, be_triggered
        halfway = entry_price - (entry_price - tp_price) * 0.5
        if not be_triggered and current_price <= halfway:
            sl_price = entry_price
            be_triggered = True
        if be_triggered and trail_atr > 0:
            new_sl = current_price + trail_atr
            if new_sl < sl_price:
                sl_price = new_sl
        time_factor = max(0.0, 1.0 - age / time_stop_sec)
        shrunk_tp = current_price - (current_price - tp_price) * (0.3 + 0.7 * time_factor)
        if shrunk_tp > tp_price and shrunk_tp < current_price:
            tp_price = shrunk_tp

    return False, None, tp_price, sl_price, be_triggered


def format_duration(start_dt, end_dt):
    total_sec = int((end_dt - start_dt).total_seconds())
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ============================================================================
# PRINT CONDITIONS
# ============================================================================
def print_conditions(sig):
    if sig is None or sig.get("bias") is None:
        print(f"  [no signal — {sig.get('reason', 'unknown') if sig else 'none'}]")
        return

    b1 = sig["backup_1m"]
    f = sig["fft"]
    v = sig["vol"]
    c = sig["cost"]
    g = sig["gates"]

    print(f"  1m backup [argmin/argmax, window={b1['window_len']}]")
    print(f"     LOW  → price={b1['cycle_low']:.4f}  bars_ago={b1['bars_ago_min']:3d}  time={b1['ts_min']}")
    print(f"     HIGH → price={b1['cycle_high']:.4f}  bars_ago={b1['bars_ago_max']:3d}  time={b1['ts_max']}")
    print(f"     Direction: {b1['direction'].upper()}  strength={b1['strength']:.2f}")

    print(f"  15s FFT [cosine circuit]")
    print(f"     LL bin={f['ll_bin']} (freq={f['ll_freq']:+.4f}, strength={f['ll_strength']:+.6f})")
    print(f"     HH bin={f['hh_bin']} (freq={f['hh_freq']:+.4f}, strength={f['hh_strength']:+.6f})")
    print(f"     Top bins: {f['top_bins']}")
    print(f"     Phase={f['phase']:+.3f}  cos(phi)={f['cos_phi']:+.3f}  I={f['i_comp']:+.6f}  Q={f['q_comp']:+.6f}")
    print(f"     Phase zone: {f['phase_zone']}")
    print(f"     Last close: {f['last_close']:.4f}  Forecast 5m: {f['forecast_price_end']:.4f}  ({f['forecast_direction']})")
    print(f"     Forecast peak={f['forecast_peak']:.4f}  trough={f['forecast_trough']:.4f}")

    print(f"  Volume confirmation ({'native side' if v.get('side_native') else 'close>=open heuristic'})")
    print(f"     Delta={v.get('delta', 0):+.4f}  buy={v.get('buy_vol', 0):.4f}  sell={v.get('sell_vol', 0):.4f}")
    print(f"     Unusual={v.get('unusual', False)}  Reversal={v.get('reversal', False)}  OK={g['vol_ok']}")

    print(f"  Risk / cost gates")
    if sig.get("cost", {}).get("reason"):
        print(f"     REJECTED: {sig['cost']['reason']}")
    else:
        print(f"     ATR={sig['atr']:.4f}  swing=[{sig['swing_low']:.4f}, {sig['swing_high']:.4f}]")
        print(f"     SL={c.get('sl_price', 0):.4f} ({c.get('sl_roe_gross', 0):+.2f}% gross)  "
              f"TP={c.get('tp_price', 0):.4f} ({c.get('tp_roe_gross', 0):+.2f}% gross)")
        print(f"     RT fee ROE={c.get('rt_fee_roe', 0):.2f}%  "
              f"TP net={c.get('tp_roe_net', 0):+.2f}%  SL net={c.get('sl_roe_net', 0):+.2f}%")
        print(f"     Payoff gross={c.get('payoff_ratio', 0):.2f}  "
              f"after fees={c.get('payoff_after_fees', 0):.2f}  "
              f"break-even prob={c.get('break_even_prob', 0):.3f}")

    print(f"  ML / meta")
    print(f"     ML prob={sig['ml_prob']:.3f}  Primary prob={sig['primary_prob']:.3f}  Meta prob={sig['meta_prob']:.3f}")
    print(f"     OB imbalance={sig['ob_imbalance']:+.3f}  Hurst={sig['hurst']:.3f}  "
          f"MW phase agree={sig['mw_agreement']:.2f}")
    print(f"     Shadow: expectancy={sig['shadow_expectancy']}  "
          f"win_rate={sig['shadow_win_rate']:.2f}  trades={sig['shadow_trades']}")
    print(f"     Forecast skill={sig['forecast_skill']:.2f}  MAE={sig['forecast_mae']:.4f}")

    print(f"  ──────────────────────────────────────────────────")
    print(f"  Gates: cost={g['cost_ok']}  phase={g['phase_ok']}  vol={g['vol_ok']}  "
          f"ml={g['ml_ok']}  meta={g['meta_ok']}  shadow={g['shadow_ok']}")
    print(f"  TAKE TRADE: {sig['take_trade']}")


# ============================================================================
# PLOT (optional)
# ============================================================================
def save_plot(candles_15s, fft_res, backup_1m,
              path="/home/z/my-project/download/fft_scalper_plot.png"):
    if fft_res is None:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        closes = fft_res["closes"]
        n = len(closes)

        fig, axes = plt.subplots(3, 1, figsize=(12, 10))

        ax = axes[0]
        ax.plot(range(n), closes, label="15s close", color="black")
        ax.axvline(fft_res["argmin_idx_15s"], color="green", linestyle="--",
                   label=f"LL (argmin idx={fft_res['argmin_idx_15s']})")
        ax.axvline(fft_res["argmax_idx_15s"], color="red", linestyle="--",
                   label=f"HH (argmax idx={fft_res['argmax_idx_15s']})")
        forecast = fft_res["forecast_prices"]
        ax.plot(range(n, n + len(forecast)), forecast, label="5-min forecast", color="blue")
        ax.axhline(fft_res["forecast_peak"], color="blue", linestyle=":", alpha=0.4, label="forecast peak")
        ax.axhline(fft_res["forecast_trough"], color="blue", linestyle=":", alpha=0.4, label="forecast trough")
        ax.set_title("15s price + LL/HH + 5-min FFT forecast (Kraken Futures)")
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3)

        ax = axes[1]
        spectrum = fft_res["spectrum"]
        magnitudes = np.abs(spectrum)
        freqs = fft_res["freqs"]
        half = n // 2
        ax.stem(freqs[:half], magnitudes[:half], linefmt="C0-", markerfmt="C0o", basefmt="k-")
        ax.set_title("FFT magnitude spectrum (positive freqs)")
        ax.set_xlabel("cycles / sample")
        ax.grid(True, alpha=0.3)

        ax = axes[2]
        top_bins = fft_res["top_bins"]
        t_arr = np.arange(n)
        cs = np.zeros(n, dtype=complex)
        for k in top_bins:
            cs += spectrum[k] * np.exp(2j * np.pi * k * t_arr / n) / n
        ax.plot(np.real(cs), np.imag(cs), "-o", markersize=2, label="I/Q trace")
        ax.plot(np.real(cs[-1]), np.imag(cs[-1]), "r*", markersize=15, label="current")
        max_abs = float(np.max(np.abs(cs))) if np.max(np.abs(cs)) > 0 else 1.0
        theta = np.linspace(0, 2 * np.pi, 100)
        ax.plot(np.cos(theta) * max_abs, np.sin(theta) * max_abs, "k--", alpha=0.3,
                label="unit circle (scaled)")
        ax.set_title("Cosine circuit (I/Q)")
        ax.set_xlabel("I (cos phi)")
        ax.set_ylabel("Q (sin phi)")
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal")

        plt.tight_layout()
        plt.savefig(path, dpi=80)
        plt.close()
        print(f"  [plot] saved to {path}")
    except Exception as e:
        print(f"  [plot] error: {e}")


# ============================================================================
# MAIN LOOP
# ============================================================================
def main():
    rt_fee_roe = 2 * ARGS.fee_per_side * ARGS.leverage * 100
    print(f"\n{'='*60}")
    print(f"FFT Scalper 15s — Kraken Futures data + KuCoin execution")
    print(f"{'='*60}")
    print(f"Kraken symbol:      {ARGS.kraken_symbol} (futures perp)")
    print(f"KuCoin contract:    {ARGS.kucoin_symbol}")
    print(f"Leverage:           {ARGS.leverage}x")
    print(f"15s window:         {ARGS.window_15s} bars (real-time WS aggregation)")
    print(f"1m window:          {ARGS.window_1m} bars (REST historical)")
    print(f"Forecast horizon:   {ARGS.horizon} bars ({ARGS.horizon * 15 / 60:.1f} min)")
    print(f"Fee per side:       {ARGS.fee_per_side * 1e4:.1f} bps maker / "
          f"{ARGS.taker_fee_per_side * 1e4:.1f} bps taker")
    print(f"RT fee ROE:         {rt_fee_roe:.2f}%")
    print(f"Payoff min:         gross={ARGS.payoff_min}  after_fees={ARGS.payoff_after_fees_min}")
    print(f"Time stop:          {ARGS.time_stop_sec}s")
    print(f"ML model:           {ARGS.ml}")
    print(f"WebSocket:          {'OFF (--no-websocket)' if ARGS.no_websocket else 'ON (real-time trades)'}")
    print(f"Live execution:     {ARGS.live and KUCOIN_CONNECTED}")
    print(f"Sim mode:           {ARGS.sim}")
    print(f"{'='*60}\n")

    engine = SignalEngine(ARGS, kraken=None)
    kraken = None

    # Fetch / generate initial data
    if ARGS.sim:
        print("  [data] sim mode — using synthetic candles")
        candles_15s_full = synthetic_candles(2000, start_price=65000.0, vol=0.0008,
                                             drift=0.0, seed=42, period_sec=15)
        candles_1m_full = synthetic_candles(1000, start_price=65000.0, vol=0.001,
                                            drift=0.0, seed=43, period_sec=60)
    else:
        kraken = KrakenFuturesClient(ARGS.kraken_symbol)
        engine.kraken = kraken

        print(f"  [data] fetching historical 1m candles from Kraken Futures REST...")
        candles_1m_full = kraken.get_candles_1m(limit=max(ARGS.window_1m + 50, ARGS.backtest_bars // 4 + 50))
        if not candles_1m_full:
            print("  [data] REST 1m fetch failed; falling back to synthetic data")
            candles_1s_full = synthetic_candles(2000, start_price=65000.0, vol=0.0008,
                                                drift=0.0, seed=42, period_sec=15)
            candles_1m_full = synthetic_candles(1000, start_price=65000.0, vol=0.001,
                                                drift=0.0, seed=43, period_sec=60)
            candles_15s_full = candles_1s_full
        else:
            # Resample 1m to 15s for the initial FFT window and backtest warmup
            print(f"  [data] got {len(candles_1m_full)} 1m bars; resampling to 15s for warmup...")
            candles_15s_full = resample_1m_to_15s(candles_1m_full)

        # Start WebSocket (real-time 15s trade aggregation)
        if not ARGS.no_websocket:
            print(f"  [ws] connecting to {KRAKEN_FUTURES_WS} ...")
            kraken.connect_websocket()
            time.sleep(2)  # let the WS subscribe complete
        else:
            print("  [ws] --no-websocket; polling /tickers each loop as a weak real-time feed")

    print(f"  [data] 15s bars: {len(candles_15s_full)}  1m bars: {len(candles_1m_full)}")

    # Instant backtest to warm up shadow trades and ML
    if not ARGS.no_backtest:
        instant_backtest(engine, candles_15s_full, candles_1m_full, verbose=True)
    else:
        print("  [backtest] skipped (--no-backtest)")

    # Optional plot
    if ARGS.plot:
        sub_15s = candles_15s_full[-ARGS.window_15s:]
        sub_1m = candles_1m_full[-ARGS.window_1m:]
        fft_res = analyze_15s_fft(sub_15s, top_bins=ARGS.top_bins, horizon=ARGS.horizon)
        backup_1m = analyze_1m_backup(sub_1m, ext_max_age=ARGS.ext_max_age)
        save_plot(sub_15s, fft_res, backup_1m)

    if ARGS.sim:
        print("\n  [sim] backtest complete. Exiting.")
        print(f"  [stats] signals={engine.n_signals} taken={engine.n_taken} "
              f"rej_cost={engine.n_rejected_cost} rej_phase={engine.n_rejected_phase} "
              f"rej_vol={engine.n_rejected_vol} rej_ml={engine.n_rejected_ml} "
              f"rej_shadow={engine.n_rejected_shadow}")
        if engine.ml is not None and hasattr(engine.ml, "n_seen"):
            print(f"  [ml] samples_seen={engine.ml.n_seen}")
        return

    # Wait for trade buffer to accumulate (real-time 15s data)
    if kraken is not None and not ARGS.no_websocket:
        print(f"  [warmup] waiting {ARGS.warmup_sec}s for WS trade buffer to accumulate...")
        t0 = time.time()
        while time.time() - t0 < ARGS.warmup_sec:
            time.sleep(1.0)
        n_trades = len(kraken.trades)
        print(f"  [warmup] trade buffer has {n_trades} trades after {ARGS.warmup_sec}s")

    # Live / paper loop
    saved_state = load_trade_state()
    if saved_state:
        print(f"  [recovery] Found saved state: {saved_state.get('mode', 'unknown')} "
              f"{saved_state.get('side', 'unknown')}")

    loop_count = 0
    last_1m_refresh = 0.0
    candles_1m_full_local = candles_1m_full

    while True:
        try:
            now = datetime.datetime.now()
            now_str = now.strftime("%Y-%m-%d %H:%M:%S")
            loop_count += 1
            now_ts = time.time()

            # Refresh 1m history (every 60s) and merge with Kraken buffer
            if kraken is not None:
                if now_ts - last_1m_refresh > 60.0:
                    fresh_1m = kraken.get_candles_1m(limit=ARGS.window_1m + 50)
                    if fresh_1m and len(fresh_1m) >= ARGS.window_1m:
                        candles_1m_full_local = fresh_1m
                        last_1m_refresh = now_ts

                # If WS disabled, poll ticker as a weak trade tick
                if ARGS.no_websocket:
                    kraken.poll_recent_trades_rest()

            if len(candles_1m_full_local) < ARGS.window_1m:
                if loop_count % 20 == 0:
                    print(f"  [data] 1m history insufficient: {len(candles_1m_full_local)}")
                time.sleep(ARGS.loop_sleep)
                continue

            # Build the 15s window: native WS trades where available, resampled 1m otherwise
            if kraken is not None:
                sub_15s = fetch_15s_candles(kraken, ARGS.window_15s)
            else:
                sub_15s = candles_15s_full[-ARGS.window_15s:]
            sub_1m = candles_1m_full_local[-ARGS.window_1m:]

            if len(sub_15s) < ARGS.window_15s:
                if loop_count % 20 == 0:
                    print(f"  [data] 15s window insufficient: {len(sub_15s)}/{ARGS.window_15s}")
                time.sleep(ARGS.loop_sleep)
                continue

            current_price = sub_15s[-1]["close"]

            # Update shadow trades with the latest price
            engine.update_shadows(current_price)

            pos = get_position_info(ARGS.kucoin_symbol)

            # Manage open trade (paper or live)
            if saved_state and saved_state.get("mode") in ("PAPER", "LIVE"):
                state_entry_ts = datetime.datetime.strptime(
                    saved_state["entry_time"], "%Y-%m-%d %H:%M:%S").timestamp()
                check_price = pos["mark_price"] if (saved_state["mode"] == "LIVE"
                                                     and pos["is_open"]
                                                     and pos["mark_price"] > 0) else current_price

                atr_now = compute_atr(sub_15s, period=14)
                closed, reason, new_tp, new_sl, new_be = manage_open_trade(
                    entry_price=saved_state["entry_price"],
                    current_price=check_price,
                    side=saved_state["side"],
                    tp_price=saved_state["tp"],
                    sl_price=saved_state["sl"],
                    time_stop_sec=ARGS.time_stop_sec,
                    entry_ts=state_entry_ts,
                    now_ts=now_ts,
                    be_triggered=saved_state.get("be_triggered", False),
                    trail_atr=atr_now * 0.5,
                )

                if not closed:
                    saved_state["tp"] = new_tp
                    saved_state["sl"] = new_sl
                    saved_state["be_triggered"] = new_be
                    save_trade_state(saved_state)

                if loop_count % 5 == 0:
                    start_dt = datetime.datetime.fromtimestamp(state_entry_ts)
                    duration = format_duration(start_dt, now)
                    print(f"\n[{now_str}] Position: {saved_state['mode']} "
                          f"{saved_state['side'].upper()}  entry={saved_state['entry_price']:.4f}  "
                          f"current={check_price:.4f}  dur={duration}")
                    print(f"  TP={new_tp:.4f}  SL={new_sl:.4f}  BE={new_be}")

                if closed:
                    if saved_state["mode"] == "LIVE" and KUCOIN_CONNECTED and pos["is_open"]:
                        try:
                            KUCOIN_CLIENT.close_position(ARGS.kucoin_symbol)
                        except Exception as e:
                            print(f"  [close] error: {e}")

                    if saved_state["side"] == "long":
                        price_change_pct = (check_price - saved_state["entry_price"]) / saved_state["entry_price"] * 100
                    else:
                        price_change_pct = (saved_state["entry_price"] - check_price) / saved_state["entry_price"] * 100
                    gross_roe = price_change_pct * ARGS.leverage
                    net_roe = gross_roe - rt_fee_roe

                    trade_result = {
                        "mode": saved_state["mode"],
                        "entry_time": saved_state["entry_time"],
                        "exit_time": now_str,
                        "type": saved_state["side"],
                        "entry_price": saved_state["entry_price"],
                        "exit_price": check_price,
                        "price_change_pct": price_change_pct,
                        "gross_roe": gross_roe,
                        "rt_fee_pct": rt_fee_roe,
                        "roe": net_roe,
                        "duration": format_duration(
                            datetime.datetime.fromtimestamp(state_entry_ts), now),
                        "reason": reason,
                    }
                    write_trade_to_journal(trade_result)
                    print(f"  [TRADE CLOSED] {reason}  net ROE={net_roe:+.2f}%")
                    clear_trade_state()
                    saved_state = None

                sig = engine.evaluate(sub_15s, sub_1m)
                time.sleep(ARGS.loop_sleep)
                continue

            # No open position: scan for signal
            sig = engine.evaluate(sub_15s, sub_1m)

            if loop_count % 5 == 0:
                native_count = sum(1 for c in sub_15s if not c.get("synthetic", False))
                print(f"\n[{now_str}] Scanning (FLAT)  price={current_price:.4f}  "
                      f"15s window native={native_count}/{len(sub_15s)}  "
                      f"trades_buffered={len(kraken.trades) if kraken else 0}")
                if sig:
                    print_conditions(sig)
                print(f"  Stats: signals={engine.n_signals} taken={engine.n_taken} "
                      f"rej_cost={engine.n_rejected_cost} rej_phase={engine.n_rejected_phase} "
                      f"rej_vol={engine.n_rejected_vol} rej_ml={engine.n_rejected_ml} "
                      f"rej_shadow={engine.n_rejected_shadow}")

            if sig and sig.get("take_trade"):
                direction = sig["bias"]
                tp_price = sig["cost"]["tp_price"]
                sl_price = sig["cost"]["sl_price"]

                if ARGS.live and KUCOIN_CONNECTED:
                    balance = get_account_balance()
                    if balance >= ARGS.min_balance:
                        side_kucoin = "buy" if direction == "long" else "sell"
                        print(f"\n  *** TAKING LIVE {direction.upper()} @ {current_price:.4f} ***")
                        if execute_entry(ARGS.kucoin_symbol, side_kucoin, balance, current_price):
                            saved_state = {
                                "active": True, "mode": "LIVE", "side": direction,
                                "entry_price": current_price, "sl": sl_price, "tp": tp_price,
                                "entry_time": now_str, "be_triggered": False,
                            }
                            save_trade_state(saved_state)
                    else:
                        print(f"  [PAPER] Insufficient balance ({balance:.2f} USDT), starting paper trade")
                        saved_state = {
                            "active": True, "mode": "PAPER", "side": direction,
                            "entry_price": current_price, "sl": sl_price, "tp": tp_price,
                            "entry_time": now_str, "be_triggered": False,
                        }
                        save_trade_state(saved_state)
                else:
                    print(f"\n  *** TAKING PAPER {direction.upper()} @ {current_price:.4f} ***")
                    saved_state = {
                        "active": True, "mode": "PAPER", "side": direction,
                        "entry_price": current_price, "sl": sl_price, "tp": tp_price,
                        "entry_time": now_str, "be_triggered": False,
                    }
                    save_trade_state(saved_state)

            time.sleep(ARGS.loop_sleep)

        except KeyboardInterrupt:
            print("\n[Bot] Shutting down safely.")
            if kraken is not None:
                kraken.disconnect_websocket()
            engine.shadow.save(SHADOW_FILE)
            break
        except Exception as e:
            print(f"\n[CRITICAL ERROR] {e}")
            traceback.print_exc()
            time.sleep(5)


if __name__ == "__main__":
    main()
