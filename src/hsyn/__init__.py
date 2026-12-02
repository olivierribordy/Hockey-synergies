"""hsyn: NHL player synergy, multiplicative RAPM and team projections.

Modules
-------
config     data directory and player-season keys
fetch      NHL API with disk cache, HTML TOI fallback
stints     shifts -> stints, event attachment, quality control
features   shot features (geometry, rebounds, rush, previous play)
pipeline   per-game processing and season runs
meta       names, positions, teams and scores from the cached play-by-play
xg         expected-goals GLM and flurry adjustment
rows       regression rows (5v5, carryover, PP) and sparse designs
rapm       additive / log-link RAPM with smoothed player-season effects
fm         chemistry (factorization machine) and spectral test
finishing  shooter finishing net of goaltending
special    power play / penalty kill with a 5v5 prior
value      contributions, goals above average, Net-Rating-like basis
evaluate   rolling-origin harness and game backtests (v1, v2)
project    team strengths, season simulation, standings projections and backtest
deploy     deployment model: lineup -> units, ice time -> team strengths
preseason  projections at puck drop from opening-night rosters
history    past in-season moves, validation of trade predictions
trade      counterfactual deployments (trades, swaps) and their decomposition
cache      disk cache for expensive fits
"""
from . import config
from .config import set_data_dir

__version__ = "0.4.0.dev0"
