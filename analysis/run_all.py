"""Reproduce every figure and result table in docs/ from the stored data snapshot.

    cmake -S . -B build && cmake --build build -j
    python analysis/run_all.py
"""
import runpy
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["validation.py", "roughness_timeseries.py", "calibrate_market.py", "identifiability.py",
         "out_of_sample.py", "model_risk.py", "make_tables.py"]

if __name__ == "__main__":
    t0 = time.time()
    for s in STEPS:
        print(f"\n=== {s} ===")
        t = time.time()
        runpy.run_path(str(HERE / s), run_name="__main__")
        print(f"--- {s}: {time.time() - t:.0f}s")
    print(f"\nall done in {(time.time() - t0) / 60:.1f} min")
