#!/usr/bin/env python
"""Fast inference wrapper - keep Python process alive for low-latency updates."""

import os
import sys
import time
import traceback


def log(msg):
    """Print to stderr."""
    print(msg, file=sys.stderr)
    sys.stderr.flush()


log(f"[wrapper] starting at {time.time():.3f}")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
log(f"[wrapper] sys.path includes: {SCRIPT_DIR}")

_start = time.time()
try:
    from inference import VolatilityObserver, fetch_latest_candles

    log(f"[wrapper] imported in {time.time() - _start:.2f}s")
except Exception as e:
    log(f"[wrapper] import failed: {e}")
    traceback.print_exc(file=sys.stderr)
    sys.exit(1)

log("[wrapper] fetching candles (before model load)...")
_fetch_start = time.time()
df = fetch_latest_candles(hours_back=6)
log(
    f"[wrapper] fetched {len(df) if df is not None else 0} candles in {time.time() - _fetch_start:.1f}s"
)

observer = VolatilityObserver(SCRIPT_DIR)

# Redirect stdout to stderr before load() which prints to stdout
_real_stdout = sys.stdout
sys.stdout = sys.stderr

if not observer.load():
    sys.stdout = _real_stdout
    print("0.500,0.000", flush=True)
    sys.exit(1)

# Restore stdout for READY signal
sys.stdout = _real_stdout

# Initialize with pre-fetched candles
if df is not None and len(df) >= 20:
    observer.init_with_candles(df)
    log(f"[wrapper] initialized with {len(df)} candles")
else:
    log(
        f"[wrapper] insufficient candles ({len(df) if df is not None else 0}), using defaults"
    )

# Send READY - Rust will then request initial prediction
print("READY", flush=True)

while True:
    try:
        line = sys.stdin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            print("0.500,0.000", flush=True)
            continue

        parts = line.split()
        cmd = parts[0]

        if cmd == "predict":
            prob, conf = observer.get_prediction()
            print(f"{prob:.3f},{conf:.3f}", flush=True)
        elif cmd == "update" and len(parts) >= 7:
            try:
                ts = int(parts[1])
                o = float(parts[2])
                h = float(parts[3])
                l = float(parts[4])
                c = float(parts[5])
                v = float(parts[6])
                observer.update_candle(ts, o, h, l, c, v)
                prob, conf = observer.get_prediction()
                print(f"{prob:.3f},{conf:.3f}", flush=True)
            except Exception as e:
                log(f"update error: {e}")
                print("0.500,0.000", flush=True)
        elif cmd == "quit":
            break
        else:
            print("0.500,0.000", flush=True)
    except Exception as e:
        log(f"error: {e}")
        print("0.500,0.000", flush=True)
