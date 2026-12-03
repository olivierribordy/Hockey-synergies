"""Per-game processing and season runs (notebook sections 5-6)."""
import numpy as np
import pandas as pd
import requests
from tqdm.auto import tqdm

from . import config
from .features import add_context, events_full, prev_event_features, shot_geometry, strength_from_stints
from .fetch import fetch_cached, html_shifts
from .stints import FEN, attach, build_stints, check, impossible, shifts_df


def process_game(g, sess):
    """Full pipeline for one game -> (stints, shots, checks), or None if unavailable / not final.

    Strength features and the `stint` key use positional indices into the unfiltered stint table,
    so they are computed before impossible stints are removed. (game, stint) links shots to stints.
    If the shift-chart API's shifts fail the checks, the game is rebuilt from the HTML TOI reports and the
    better version is kept (checks get source='html').
    """
    got = fetch_cached(g, sess)
    if got is None:
        return None
    pbp, sh, box = got
    st, fen, c = _build(pbp, sh, box)
    if not c["ok"]:                                       # API shifts fail the checks: try the HTML TOI reports
        try:
            sh2 = html_shifts(g, pbp, sess)
            if sh2:
                st2, fen2, c2 = _build(pbp, sh2, box)
                if c2["ok"] or (c2["dtoi"] < c["dtoi"] if np.isfinite(c2["dtoi"]) else False):
                    st, fen, c = st2, fen2, dict(c2, source="html")
        except Exception:
            pass
    st = st[~impossible(st)]
    return st.assign(game=g), fen.assign(game=g), c


def _build(pbp, sh, box):
    """Stints, shots and checks of one game from a given shift table (unfiltered stints)."""
    st = build_stints(shifts_df(pbp, sh))
    ev = events_full(pbp)
    fen, fo = ev[ev.type.isin(FEN)].copy(), ev[ev.type == "faceoff"]
    st, fen = attach(st, fen)
    st, fen = add_context(st, fo), shot_geometry(fen)
    fen = prev_event_features(pbp, fen)
    fen = strength_from_stints(st, fen)
    st["stint"] = st.index
    return st, fen, check(st, fen, pbp, box)


def run_season(year, n_games=1312):
    """Process games {year}020001 ... {year}02{n_games} and write stints_{year}.parquet,
    shots_{year}.parquet and log_{year}.csv in the data directory.

    Exceptions inside a game are logged (column `error`) and never stop the run. Games that are not
    final are skipped and not cached. Returns (stints, shots, log).
    """
    sess, S, F, log = requests.Session(), [], [], []
    for k in tqdm(range(1, n_games + 1)):
        g = int(f"{year}02{k:04d}")
        try:
            r = process_game(g, sess)
        except Exception as e:
            log.append(dict(game=g, error=repr(e), ok=False))
            continue
        if r is None:
            continue
        st, fen, c = r
        log.append(dict(game=g, **c))
        if c["ok"]:
            S.append(st)
            F.append(fen)
    if not S:
        raise RuntimeError(pd.DataFrame(log).head().to_string())
    st, fen, log = pd.concat(S, ignore_index=True), pd.concat(F, ignore_index=True), pd.DataFrame(log)
    for c in ("H", "A", "HG", "AG"):
        st[c] = st[c].map(sorted)                  # frozensets -> sorted lists for parquet
    st.to_parquet(config.path(f"stints_{year}.parquet"))
    fen.to_parquet(config.path(f"shots_{year}.parquet"))
    log.to_csv(config.path(f"log_{year}.csv"), index=False)
    return st, fen, log


def summary(st, fen, log):
    """Print season-level sanity checks."""
    n = log.ok.sum()
    ev5 = st[(st.nH == 5) & (st.nA == 5) & (st.HG.map(len) == 1) & (st.AG.map(len) == 1)]
    s = fen[~fen.empty_net]
    gl = s[s.type == "goal"]
    print(f"games ok/logged: {n}/{len(log)}")
    print(log[~log.ok].head(10).to_string())
    print(f"5v5 min/game: {ev5.dur.sum() / 60 / n:.1f}")
    print(f"Fenwick/game: {len(fen) / n:.1f},  Sh% (non-EN): {len(gl) / len(s):.3f}")
    print(f"median dist  all: {s.dist.median():.1f}  goals: {gl.dist.median():.1f}")
    print(f"non-EN goals with dist > 89: {(gl.dist > 89).mean():.4f}")
    print(f"Sh% rebound vs not: {s[s.rebound].type.eq('goal').mean():.3f} / "
          f"{s[~s.rebound].type.eq('goal').mean():.3f}")
    print(f"zone starts (home view): {st.zs.value_counts().to_dict()}")
