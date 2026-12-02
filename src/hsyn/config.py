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

FIRST_SEASON = 2021          # player-season keys are player * 10 + (season - FIRST_SEASON)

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


def ps_key(player, season):
    """Player-season key player * 10 + (season - FIRST_SEASON) (works on scalars and arrays)."""
    return player * 10 + (season - FIRST_SEASON)


def key_player(key):
    return key // 10


def key_season(key):
    return FIRST_SEASON + key % 10


# usage term in the prior level of player effects (rapm.usage_covariate); validated in-season (evaluate.cv_usage)
USAGE_PRIOR = True


def prior_tag():
    """Suffix of cache keys of fits that depend on the prior options (so caches of other settings are not reused)."""
    return "_u" if USAGE_PRIOR else ""
