"""Shifts -> stints, event attachment and per-game quality control (notebook sections 2 and 5).

A stint is a maximal interval during which the on-ice set (home skaters, away skaters,
home goalie, away goalie) is constant. Events at time t belong to the stint with start < t <= end.
"""
import numpy as np
import pandas as pd

# Fenwick event types (unblocked shot attempts)
FEN = {"shot-on-goal", "missed-shot", "goal"}
# zone seen from the other team
FLIP = {"O": "D", "D": "O", "N": "N"}


def mmss(s):
    """'MM:SS' -> seconds; NaN if missing or malformed (some 2019-20 / 2020-21 shift rows)."""
    try:
        m, x = str(s).split(":")
        return 60 * int(m) + int(x)
    except (ValueError, TypeError):
        return np.nan


def gsec(period, t):
    """(period, 'MM:SS' elapsed in period) -> continuous game time in seconds."""
    return 1200 * (period - 1) + mmss(t)


def shifts_df(pbp, sh):
    """Clean shift table for one game.

    Parameters
    ----------
    pbp : dict   play-by-play JSON (used for positions, home team ID, shootout detection)
    sh  : list   rows of the shift-chart endpoint (or of fetch.html_shifts)

    Returns
    -------
    DataFrame with one row per shift: playerId, side ('H'/'A'), pos ('C','L','R','D','G'),
    period, start, end (continuous game seconds).

    Notes: typeCode 517 = real shifts (505 rows are goal annotations); shootout periods and
    zero-length shifts are dropped.
    """
    pos = {r["playerId"]: r["positionCode"] for r in pbp["rosterSpots"]}
    so = {p["periodDescriptor"]["number"] for p in pbp["plays"]
          if p["periodDescriptor"]["periodType"] == "SO"}
    df = pd.DataFrame(sh)
    df = df[(df.typeCode == 517) & df.duration.notna() & ~df.period.isin(so)].copy()
    df["start"] = [gsec(p, t) for p, t in zip(df.period, df.startTime)]
    df["end"] = [gsec(p, t) for p, t in zip(df.period, df.endTime)]
    dur = np.array([mmss(d) for d in df.duration], float)
    df["end"] = df.end.fillna(df.start + dur)                 # missing end time: start + duration
    df = df[df.start.notna() & df.end.notna() & (df.end > df.start)]
    df["pos"] = df.playerId.map(pos)
    df["side"] = np.where(df.teamId == pbp["homeTeam"]["id"], "H", "A")
    return df[["playerId", "side", "pos", "period", "start", "end"]]


def build_stints(df):
    """Build stints (maximal intervals with constant on-ice sets) from a shift table.

    Returns one row per stint, in chronological order, with columns
      start, end, dur          interval and duration (s)
      H, A                     frozensets of home / away skater IDs (goalies excluded)
      HG, AG                   frozensets of home / away goalie IDs (empty if net is empty)
      nH, nA                   number of home / away skaters
    The positional index of this frame is the stint number within the game.
    """
    bp, rows = np.unique(np.r_[df.start, df.end]), []
    for a, b in zip(bp[:-1], bp[1:]):
        on = df[(df.start <= a) & (df.end >= b)]           # on ice for the whole elementary interval
        if on.empty:
            continue                                       # intermissions
        sk, g = on.pos != "G", on.pos == "G"
        key = tuple(frozenset(on.playerId[m & (on.side == s)])
                    for m in (sk, g) for s in ("H", "A"))
        if rows and rows[-1]["key"] == key and rows[-1]["end"] == a:
            rows[-1]["end"] = b                            # unchanged and contiguous: extend
        else:
            rows.append(dict(key=key, start=a, end=b))
    st = pd.DataFrame(rows)
    st[["H", "A", "HG", "AG"]] = pd.DataFrame(st.key.tolist(), index=st.index)
    st = st.drop(columns="key")
    st["dur"] = st.end - st.start
    st["nH"], st["nA"] = st.H.map(len), st.A.map(len)
    return st


def attach(st, ev):
    """Assign each event to its stint (start < t <= end) and count Fenwick attempts / goals per stint.

    Returns
    -------
    st : stints with new columns FH, FA (Fenwick for home / away) and GH, GA (goals)
    ev : events inside a stint, with a new column `stint` (positional index into `st`)
    """
    i = np.searchsorted(st.end.values, ev.t.values, side="left")          # first stint with end >= t
    ok = (i < len(st)) & (st.start.values[np.minimum(i, len(st) - 1)] < ev.t.values)
    ev = ev[ok].assign(stint=i[ok])
    for s in ("H", "A"):
        e = ev[ev.side == s]
        st[f"F{s}"] = e.groupby("stint").size().reindex(st.index, fill_value=0)
        st[f"G{s}"] = e[e.type == "goal"].groupby("stint").size().reindex(st.index, fill_value=0)
    return st, ev


def impossible(st):
    """Boolean mask of physically impossible stints: > 6 players incl. goalie on a side, or < 3 skaters."""
    nHG, nAG = st.HG.map(len), st.AG.map(len)
    return (st.nH + nHG > 6) | (st.nA + nAG > 6) | (st.nH < 3) | (st.nA < 3)


def check(st, fen, pbp, box):
    """Quality-control metrics for one game, computed on the UNFILTERED stints.

    dtoi      max |stint TOI - official TOI| over skaters (s)
    match     share of events whose situationCode skater counts match the stint
    goals_ok  stint goals == official score (shootout winner +1 allowed)
    bad_s     seconds in impossible stints
    ok        dtoi <= 60 and goals_ok and bad_s <= 60 (the shifts themselves: totals, timing of goals, consistency)
    match_ok  match >= .96 -- informative only: the play-by-play situation codes are unreliable in some seasons
              (2019-20: 114 games with exact TOI and goals but match ~0.68), and strengths come from the stints
    """
    toi = pd.Series(dtype=float)
    for col in ("H", "A"):
        toi = toi.add(st.explode(col).groupby(col).dur.sum(), fill_value=0)
    off = {p["playerId"]: mmss(p.get("toi")) for side in ("homeTeam", "awayTeam")
           for grp in ("forwards", "defense") for p in box["playerByGameStats"][side][grp]}
    dtoi = max((abs(toi.get(k, 0) - v) for k, v in off.items() if np.isfinite(v)), default=np.nan)
    e = fen.dropna(subset=["sit"])
    match = ((st.nA.values[e.stint] == e.sit.str[1].astype(int).values) &
             (st.nH.values[e.stint] == e.sit.str[2].astype(int).values)).mean()
    so = any(p["periodDescriptor"]["periodType"] == "SO" for p in pbp["plays"])
    dg = (pbp["homeTeam"]["score"] - st.GH.sum(), pbp["awayTeam"]["score"] - st.GA.sum())
    goals_ok = dg == (0, 0) or (so and sorted(dg) == [0, 1])
    bad_s = int(st.dur[impossible(st)].sum())
    return dict(dtoi=dtoi, match=match, goals_ok=goals_ok, bad_s=bad_s,
                ok=bool(np.isfinite(dtoi) and dtoi <= 60 and goals_ok and bad_s <= 60), match_ok=bool(match >= .96))
