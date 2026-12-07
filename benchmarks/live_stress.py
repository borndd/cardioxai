"""Live stress test for the presentation: starts the API, ramps up concurrent clients
and prints a dashboard every second (throughput, p50/p95 latency, errors, memory, CPU).

    python manage.py stress-live --max-concurrency 64
"""
from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from cardioxai import config, data

from .common import RAW, ServerProcess, ensure_dirs
from .experiments import _records


def main(max_concurrency: int = 64, seconds_per_level: float = 8.0):
    import requests
    ensure_dirs()
    df = data.load_clean()
    _, X_te, _, _ = data.split(df, seed=config.SEED)
    recs = _records(X_te)
    window = deque()                       # (time, latency_ms, ok)
    lock = threading.Lock()
    levels = [1]
    while levels[-1] * 2 <= max_concurrency:
        levels.append(levels[-1] * 2)

    print("Starting the CardioXAI API ...")
    with ServerProcess(db_path=RAW / "live.db") as srv:
        print(f"API up at {srv.url}\n")
        print(f"{'clients':>8} {'req/s':>8} {'p50 ms':>8} {'p95 ms':>8} {'errors':>7} {'RSS MB':>7} {'CPU %':>6}")
        srv.cpu_percent()
        for w in levels:
            stop = time.perf_counter() + seconds_per_level

            def client(cid):
                s = requests.Session()
                k = cid
                while time.perf_counter() < stop:
                    t0 = time.perf_counter()
                    try:
                        ok = s.post(srv.url + "/api/v1/assess", json=recs[k % len(recs)], timeout=5).status_code == 200
                    except requests.exceptions.RequestException:
                        ok = False
                    with lock:
                        window.append((time.perf_counter(), (time.perf_counter() - t0) * 1000, ok))
                    k += w

            threads = [threading.Thread(target=client, args=(i,), daemon=True) for i in range(w)]
            for t in threads:
                t.start()
            while time.perf_counter() < stop:
                time.sleep(1.0)
                now = time.perf_counter()
                with lock:
                    while window and window[0][0] < now - 1.0:
                        window.popleft()
                    lat = [x[1] for x in window]
                    errs = sum(1 for x in window if not x[2])
                if lat:
                    print(f"{w:>8} {len(lat):>8} {np.percentile(lat, 50):>8.1f} {np.percentile(lat, 95):>8.1f} "
                          f"{errs:>7} {srv.rss_mb():>7.0f} {srv.cpu_percent():>6.0f}", flush=True)
            for t in threads:
                t.join()
    print("\nStress test finished; the API was stopped.")
