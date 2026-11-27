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


def game_teams(years):
    """game ID -> (home abbrev, away abbrev)."""
    out = {}
    for y in years:
        for g, j in iter_pbp(y):
            out[g] = (j["homeTeam"]["abbrev"], j["awayTeam"]["abbrev"])
    return out


def season_scores(y):
    """Final scores of the cached games of season y (shootout winner included): columns home, away, hs, as_."""
    rows = [dict(game=g, home=j["homeTeam"]["abbrev"], away=j["awayTeam"]["abbrev"],
                 hs=j["homeTeam"]["score"], as_=j["awayTeam"]["score"]) for g, j in iter_pbp(y)]
    return pd.DataFrame(rows).set_index("game")
