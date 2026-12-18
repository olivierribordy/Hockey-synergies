"""Daily market comparison, run by launchd (see docs/market.md).

    python market_daily.py morning   # 11:00: lines + predictions
    python market_daily.py close     # before the games: evening lines
"""
import sys
import traceback

DATA_DIR = "~/Documents/Doctorat/Code/Hockey Analytics/Data"
DATA_VERSION = "xg-2026-12-08"
FIRST_SEASON, LAST_SEASON = 2010, 2026

import hsyn
from hsyn import config, market, workflow

hsyn.set_data_dir(DATA_DIR)
config.set_first_season(FIRST_SEASON)
snap = sys.argv[1] if len(sys.argv) > 1 else "morning"
try:
    market.fetch_lines(snapshot=snap)
    if snap == "morning":
        F = workflow.final_model(list(range(FIRST_SEASON, LAST_SEASON + 1)), DATA_VERSION)
        print(market.predict_day(s=F["s"], pos=F["pos"], info=F["info"]))
except Exception:
    traceback.print_exc()
    sys.exit(1)
