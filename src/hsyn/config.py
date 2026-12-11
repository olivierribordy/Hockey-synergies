"""Paths and global constants.

All data files live in one data directory (default: the current working directory, or the
environment variable ``HSYN_DATA``), with the same layout as the original notebook:

    raw/{game}_pbp.json.gz, raw/{game}_sh.json.gz, raw/{game}_box.json.gz, raw/{game}_T{H,V}.html.gz
    stints_{year}.parquet, shots_{year}.parquet, log_{year}.csv      (run_season)
    shots_x.parquet, stints_x_{year}.parquet                          (fit_xg)
    cache/*.pkl                                                       (hsyn.cache.memo)

Point the package at an existing folder with ``hsyn.config.set_data_dir(path)``.
"""
import os
import pathlib

FIRST_SEASON = 2010          # first season of the data used by default (set_first_season to change it)
KEY_BASE, KEY_MULT = 2000, 100   # player-season keys: player * KEY_MULT + (season - KEY_BASE); fixed, data-independent
KEY_SCHEMA = "k100"          # part of every cache key (cache.memo): caches built with another encoding are never reused

_DATA = pathlib.Path(os.environ.get("HSYN_DATA", "."))


def set_data_dir(path):
    """Use `path` as the data directory for every read and write of the package."""
    global _DATA
    _DATA = pathlib.Path(path).expanduser()


def data_dir():
    """Current data directory."""
    return _DATA


def raw_dir():
    """Directory of the cached API responses (created on demand)."""
    d = _DATA / "raw"
    d.mkdir(parents=True, exist_ok=True)
    return d


def path(name):
    """Path of a data file inside the data directory."""
    return _DATA / name


def set_first_season(season):
    """First season of the data (default 2015): the range of every fit and backtest starts there."""
    global FIRST_SEASON
    FIRST_SEASON = int(season)


def ps_key(player, season):
    """Player-season key player * KEY_MULT + (season - KEY_BASE) (works on scalars and arrays)."""
    return player * KEY_MULT + (season - KEY_BASE)


def key_player(key):
    return key // KEY_MULT


def key_season(key):
    return KEY_BASE + key % KEY_MULT


# usage term in the prior level of player effects (rapm.usage_covariate); validated in-season (evaluate.cv_usage)
USAGE_PRIOR = True
RINK_ADJUST = False         # xG: arena correction of shot distance (xg.rink_adjust); refit xG to apply


SYNERGY_GATE = False       # deployment synergy only for pairs already observed together (deploy.set_gate)
L0_5V5 = None              # level penalty of the 5v5 ratings: None = rapm.L0 (1e4), a scalar, or (offense, defense)


def prior_tag():
    """Suffix of cache keys of fits that depend on the prior options (so caches of other settings are not reused)."""
    tag = "_u" if USAGE_PRIOR else ""
    if L0_5V5 is not None:
        o, d = (L0_5V5, L0_5V5) if not isinstance(L0_5V5, (tuple, list)) else L0_5V5
        tag += f"_l0{o:g}-{d:g}"
    return tag
