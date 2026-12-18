"""Daily market comparison, run by launchd.

    python -m hsyn.market_daily morning   # 11:00: lines + predictions
    python -m hsyn.market_daily close     # before the evening games: lines only
Settings below can be overridden by the environment variables HSYN_DATA_DIR and HSYN_DATA_VERSION.
"""
import datetime as dt
import os
import sys
import traceback

DATA_DIR = os.environ.get("HSYN_DATA_DIR", "~/Documents/Doctorat/Code/Hockey Analytics/Data")
DATA_VERSION = os.environ.get("HSYN_DATA_VERSION", "xg-2026-12-08")
FIRST_SEASON, LAST_SEASON = 2010, 2026

import hsyn
from hsyn import config, market, workflow

hsyn.set_data_dir(DATA_DIR)
config.set_first_season(FIRST_SEASON)
snap = sys.argv[1] if len(sys.argv) > 1 else "morning"
print(f"===== {dt.datetime.now():%Y-%m-%d %H:%M} {snap}", flush=True)
try:
    market.fetch_lines(snapshot=snap)
    if snap == "morning":
        F = workflow.final_model(list(range(FIRST_SEASON, LAST_SEASON + 1)), DATA_VERSION)
        print(market.predict_day(s=F["s"], pos=F["pos"], info=F["info"]))
except Exception:
    traceback.print_exc()
    sys.exit(1)
