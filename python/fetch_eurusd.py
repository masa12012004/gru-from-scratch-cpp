"""
fetch_eurusd.py
----------------
Pulls EURUSD 15-minute candles for roughly the last 2 years from a running
MetaTrader 5 terminal and saves them to a CSV that our C++ pipeline will read.

Requirements:
    pip install MetaTrader5 pandas pytz

The MetaTrader 5 desktop terminal must be installed and, ideally, already
logged in to your broker account before you run this.
"""

import os
from datetime import datetime, timedelta

import pandas as pd
import pytz
import MetaTrader5 as mt5


# ----------------------------------------------------------------------
# Configuration -- edit these if needed
# ----------------------------------------------------------------------
SYMBOL      = "EURUSD"
TIMEFRAME   = mt5.TIMEFRAME_M15          # 15-minute candles
YEARS_BACK  = 2
# Resolves to <repo-root>/data unless EURUSD_DATA_DIR is set.
OUTPUT_DIR  = os.environ.get(
    "EURUSD_DATA_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"),
)
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "EURUSD_M15.csv")

# Credentials are read from the environment -- never hard-code them here,
# and never commit them. Leave all three unset and MT5 uses whichever
# account is already logged in to the terminal, which is the normal case.
#
#   export MT5_LOGIN=12345678
#   export MT5_PASSWORD=...        (prefer your shell's secret store)
#   export MT5_SERVER=MetaQuotes-Demo
MT5_LOGIN    = int(os.environ["MT5_LOGIN"]) if os.environ.get("MT5_LOGIN") else None
MT5_PASSWORD = os.environ.get("MT5_PASSWORD") or None
MT5_SERVER   = os.environ.get("MT5_SERVER") or None
# Optional: full path to terminal64.exe if initialize() can't find it on its own.
MT5_PATH     = None      # e.g. r"C:\Program Files\MetaTrader 5\terminal64.exe"


def connect():
    """Start the connection to the MT5 terminal."""
    kwargs = {}
    if MT5_PATH:
        kwargs["path"] = MT5_PATH
    if MT5_LOGIN and MT5_PASSWORD and MT5_SERVER:
        kwargs.update(login=MT5_LOGIN, password=MT5_PASSWORD, server=MT5_SERVER)

    if not mt5.initialize(**kwargs):
        raise RuntimeError(f"initialize() failed, error = {mt5.last_error()}")

    info = mt5.terminal_info()
    acct = mt5.account_info()
    print("Connected to MetaTrader 5")
    if info:
        print(f"  Terminal : {info.name}  (connected={info.connected})")
    if acct:
        print(f"  Account  : {acct.login} @ {acct.server}")


def ensure_symbol(symbol):
    """Make sure the symbol exists and is visible in Market Watch."""
    if mt5.symbol_info(symbol) is None:
        raise RuntimeError(
            f"Symbol '{symbol}' not found. Your broker may use a suffix "
            f"(e.g. 'EURUSD.a' or 'EURUSDm'). Open Market Watch in the "
            f"terminal to see the exact name."
        )
    # 'True' makes the symbol visible in Market Watch, which is required
    # before history can be pulled for it.
    if not mt5.symbol_select(symbol, True):
        raise RuntimeError(f"Failed to select symbol '{symbol}'")


def fetch_rates(symbol, timeframe, years_back):
    """Download OHLC candles for the requested date range."""
    # Use timezone-aware UTC datetimes. MT5 treats *naive* datetimes as
    # local time, which silently shifts your window by your UTC offset.
    utc = pytz.timezone("Etc/UTC")
    date_to   = datetime.now(tz=utc)
    date_from = date_to - timedelta(days=365 * years_back)

    rates = mt5.copy_rates_range(symbol, timeframe, date_from, date_to)
    if rates is None or len(rates) == 0:
        raise RuntimeError(
            "No data returned. The terminal probably hasn't cached this "
            "history yet. Fix: open the EURUSD M15 chart in MT5, press the "
            "Home key / scroll left until ~2 years of bars load, then rerun. "
            f"(last_error = {mt5.last_error()})"
        )
    return rates


def to_dataframe(rates):
    """Convert the raw numpy structured array into a tidy DataFrame."""
    df = pd.DataFrame(rates)
    # MT5 returns 'time' as a Unix timestamp in seconds (server/UTC time).
    df["time"] = pd.to_datetime(df["time"], unit="s")
    # Keep only the columns our C++ code will use.
    cols = ["time", "open", "high", "low", "close", "tick_volume", "spread"]
    df = df[[c for c in cols if c in df.columns]]
    df = df.sort_values("time").reset_index(drop=True)
    return df


def main():
    connect()
    try:
        ensure_symbol(SYMBOL)
        rates = fetch_rates(SYMBOL, TIMEFRAME, YEARS_BACK)
        df = to_dataframe(rates)

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        df.to_csv(OUTPUT_FILE, index=False)

        print(f"\nSaved {len(df):,} candles to:\n  {OUTPUT_FILE}")
        print("\nFirst rows:")
        print(df.head())
        print("\nLast rows:")
        print(df.tail())
    finally:
        mt5.shutdown()
        print("\nConnection closed.")


if __name__ == "__main__":
    main()