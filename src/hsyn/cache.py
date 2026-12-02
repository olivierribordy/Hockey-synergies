"""Disk cache for expensive fits (pickles in {data dir}/cache/).

    mfit = memo("final_ll_fm_2021-2026", fit_ll_fm, YEARS, k=4, mu_rel=0.8)

The first call computes and saves; later calls (even in a new kernel) load the pickle.
Use refresh=True after the underlying data changed (e.g. new games, refitted xG). The file name also carries the
player-season key encoding and the first season of the data, so caches built under other settings are never reused.
"""
import pickle

from . import config


def memo(name, fn, *args, refresh=False, **kwargs):
    """Return fn(*args, **kwargs), cached on disk under `name`."""
    d = config.data_dir() / "cache"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}__{config.KEY_SCHEMA}_fs{config.FIRST_SEASON}.pkl"   # key encoding and data start in the key
    if p.exists() and not refresh:
        with open(p, "rb") as f:
            return pickle.load(f)
    out = fn(*args, **kwargs)
    with open(p, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    return out


def clear(prefix=""):
    """Delete cached fits whose name starts with `prefix` (all if empty)."""
    for p in (config.data_dir() / "cache").glob(f"{prefix}*.pkl"):
        p.unlink()
