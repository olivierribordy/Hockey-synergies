"""Metadata read from the cached play-by-play: names, positions, teams, final scores."""
import pandas as pd

from .fetch import iter_pbp


def names(years):
    """playerId -> 'First Last'."""
    nm = {}
    for y in years:
        for _, j in iter_pbp(y):
            for p in j["rosterSpots"]:
                nm[p["playerId"]] = f'{p["firstName"]["default"]} {p["lastName"]["default"]}'
    return nm


def positions(years):
    """playerId -> 'F' / 'D' / 'G'."""
    pos = {}
    for y in years:
        for _, j in iter_pbp(y):
            for p in j["rosterSpots"]:
                pos[p["playerId"]] = {"D": "D", "G": "G"}.get(p["positionCode"], "F")
    return pos


def games_played(S):
    """Games dressed by every player in season S (all teams): Series by player ID."""
    from collections import Counter
    c = Counter()
    for _, j in iter_pbp(S):
        c.update(p["playerId"] for p in j["rosterSpots"])
    return pd.Series(c, dtype=float)


def appearances(S):
    """Games played in season S: skaters dressed (roster spots) and goalies who were in net. Series by player ID."""
    from collections import Counter
    c = Counter()
    for _, j in iter_pbp(S):
        c.update(p["playerId"] for p in j["rosterSpots"] if p.get("positionCode") != "G")
        c.update({pl["details"]["goalieInNetId"] for pl in j.get("plays", [])
                  if pl.get("details", {}).get("goalieInNetId")})
    return pd.Series(c, dtype=float)


def game_teams(years):
    """game ID -> (home abbrev, away abbrev)."""
    out = {}
    for y in years:
        for g, j in iter_pbp(y):
            out[g] = (j["homeTeam"]["abbrev"], j["awayTeam"]["abbrev"])
    return out


def last_period(y):
    """How each game of season y ended: Series game -> 'REG', 'OT' or 'SO' (gameOutcome.lastPeriodType)."""
    return pd.Series({g: (j.get("gameOutcome") or {}).get("lastPeriodType") for g, j in iter_pbp(y)}, dtype=object)


def season_scores(y):
    """Final scores of the cached games of season y (shootout winner included): columns home, away, hs, as_."""
    rows = [dict(game=g, home=j["homeTeam"]["abbrev"], away=j["awayTeam"]["abbrev"],
                 hs=j["homeTeam"]["score"], as_=j["awayTeam"]["score"]) for g, j in iter_pbp(y)]
    return pd.DataFrame(rows).set_index("game")


PLAYER = "https://api-web.nhle.com/v1/player/{p}/landing"


def player_info(ids, sleep=0.05):
    """Birth date and NHL debut season of players (landing endpoint, cached as raw/player_{id}.json.gz).

    Returns DataFrame indexed by player: birth (Timestamp), debut (first regular season with NHL games,
    as a start year, e.g. 2015 for 2015-16), pos.
    """
    import requests

    from . import config
    from .fetch import cget
    sess, rows = requests.Session(), []
    for p in ids:
        j = cget(PLAYER.format(p=int(p)), config.raw_dir() / f"player_{int(p)}.json.gz", sess)
        if j is None:
            continue
        nhl = [t["season"] // 10000 for t in j.get("seasonTotals", [])
               if t.get("leagueAbbrev") == "NHL" and t.get("gameTypeId") == 2 and t.get("gamesPlayed", 0) > 0]
        rows.append(dict(player=int(p), birth=pd.Timestamp(j.get("birthDate")) if j.get("birthDate") else pd.NaT,
                         debut=min(nhl) if nhl else None, pos=j.get("position")))
    return pd.DataFrame(rows).set_index("player")


def age_on(info, season):
    """Age (years, float) of each player on Jan. 1 of season `season` (e.g. 2025 -> Jan. 1, 2026)."""
    return (pd.Timestamp(f"{season + 1}-01-01") - info.birth).dt.days / 365.25
