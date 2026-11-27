"""Event tables and shot features (notebook section 4)."""
import numpy as np
import pandas as pd

from .stints import FEN, FLIP, gsec

SHOT_TYPES = {"wrist", "snap", "slap", "backhand", "tip-in", "deflected", "wrap-around"}


def events_full(pbp):
    """Fenwick attempts and faceoffs of one game (shootout excluded).

    Columns: order (NHL sortOrder), t (game s), period, type, side (owner 'H'/'A'), x, y (raw rink
    coordinates), zone (owner's view), sit (situationCode), shot (None -> 'wrist', rare -> 'other'), shooter.
    """
    home, ev = pbp["homeTeam"]["id"], []
    for p in pbp["plays"]:
        pdsc, k = p["periodDescriptor"], p["typeDescKey"]
        if pdsc["periodType"] == "SO" or k not in FEN | {"faceoff"}:
            continue
        d = p.get("details", {})
        ev.append(dict(order=p["sortOrder"], t=gsec(pdsc["number"], p["timeInPeriod"]), period=pdsc["number"],
                       type=k, side="H" if d.get("eventOwnerTeamId") == home else "A",
                       x=d.get("xCoord"), y=d.get("yCoord"), zone=d.get("zoneCode"),
                       sit=p.get("situationCode"),
                       shot=(lambda s: s if s in SHOT_TYPES else ("wrist" if s is None else "other"))(d.get("shotType")),
                       shooter=d.get("shootingPlayerId", d.get("scoringPlayerId"))))
    return pd.DataFrame(ev)


def strength_from_stints(st, fen):
    """Add strength ('5v4' from the shooter's view) and empty_net to shots, from their stint.

    Must be called BEFORE impossible stints are removed (fen.stint is positional in the unfiltered table).
    """
    i, H = fen.stint.values, fen.side.values == "H"
    nH, nA = st.nH.values[i], st.nA.values[i]
    gH, gA = st.HG.map(len).values[i], st.AG.map(len).values[i]
    own, opp = np.where(H, nH, nA), np.where(H, nA, nH)
    return fen.assign(strength=[f"{a}v{b}" for a, b in zip(own, opp)],
                      empty_net=np.where(H, gA, gH) == 0)


def shot_geometry(fen):
    """Add dist (ft), angle (deg, unsigned), sangle (signed), rebound (same team <= 3 s earlier, same period)
    and dangle (|change of signed angle| for rebounds). Returns the frame sorted by time."""
    net = 89 * np.sign(fen.groupby(["period", "side"]).x.transform("median"))   # attacked net from median x
    dx = (net - fen.x) * np.sign(net)
    fen = fen.assign(dist=np.hypot(dx, fen.y),
                     angle=np.degrees(np.arctan2(fen.y.abs(), dx)),
                     sangle=np.degrees(np.arctan2(fen.y * np.sign(net), dx))).sort_values("t")
    g = fen.groupby(["period", "side"])
    fen["rebound"] = (fen.t - g.t.shift()) <= 3
    fen["dangle"] = np.where(fen.rebound, (fen.sangle - g.sangle.shift()).abs(), 0.0)
    return fen


def add_context(st, fo):
    """Stint context (home view): score before the stint, zone start 'O'/'N'/'D' if a faceoff opens it (NaN = on the fly)."""
    st["score"] = (st.GH - st.GA).cumsum().shift(fill_value=0)
    flip = fo.zone.map({"O": "D", "D": "O", "N": "N"})
    zH = pd.Series(np.where(fo.side == "H", fo.zone, flip), index=fo.t.values)
    st["zs"] = st.start.map(zH[~zH.index.duplicated()])
    return st


def prev_event_features(pbp, fen):
    """Features of the play immediately preceding each shot (same period only).

    New columns: prev_ptype, prev_pside, prev_pzone, dt_prev (s), dprev (ft), speed (ft/s),
    rush (previous play in the shooting team's N or D zone, <= 4 s earlier).
    """
    home, rows = pbp["homeTeam"]["id"], []
    for p in pbp["plays"]:
        pdsc = p["periodDescriptor"]
        if pdsc["periodType"] == "SO":
            continue
        d = p.get("details", {})
        rows.append(dict(order=p["sortOrder"], pt=gsec(pdsc["number"], p["timeInPeriod"]),
                         pperiod=pdsc["number"], ptype=p["typeDescKey"],
                         pside="H" if d.get("eventOwnerTeamId") == home else "A",
                         pzone=d.get("zoneCode"), px=d.get("xCoord"), py=d.get("yCoord")))
    al = pd.DataFrame(rows).sort_values("order").reset_index(drop=True)
    # blocked-shot zones are relative to the non-owner: bring them to the owner convention
    al.loc[al.ptype == "blocked-shot", "pzone"] = al.pzone.map(FLIP)
    pv = al.shift().add_prefix("prev_")
    pv["order"] = al.order
    pv = pv[al.pperiod == pv.prev_pperiod]
    fen = fen.merge(pv[["order", "prev_pt", "prev_ptype", "prev_pside", "prev_pzone",
                        "prev_px", "prev_py"]], on="order", how="left")
    fen["dt_prev"] = fen.t - fen.prev_pt
    fen["dprev"] = np.hypot(fen.x - fen.prev_px, fen.y - fen.prev_py)
    fen["speed"] = fen.dprev / np.maximum(fen.dt_prev, 1)
    zone = np.where(fen.prev_pside == fen.side, fen.prev_pzone, fen.prev_pzone.map(FLIP))
    fen["rush"] = (fen.dt_prev <= 4).values & pd.Series(zone).isin(["N", "D"]).values
    return fen.drop(columns=["prev_pt", "prev_px", "prev_py"])
