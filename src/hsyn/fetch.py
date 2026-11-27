"""NHL API access with an on-disk gzip cache, and the HTML time-on-ice fallback (notebook sections 1, 3, 3.1).

Three endpoints are used per game: play-by-play (events, rosters, final score), shift charts
(who is on the ice, to the second) and boxscore (official TOI, used for quality control).
When the shift-chart API returns no rows, shifts are rebuilt from the HTML TOI reports.
"""
import gzip
import json
import re
import time

import requests

from . import config

# NHL API endpoints; {g} is the 10-digit game ID, e.g. 2025020001
PBP = "https://api-web.nhle.com/v1/gamecenter/{g}/play-by-play"
BOX = "https://api-web.nhle.com/v1/gamecenter/{g}/boxscore"
SHIFTS = "https://api.nhle.com/stats/rest/en/shiftcharts?cayenneExp=gameId={g}"
TOI_URL = "https://www.nhl.com/scores/htmlreports/{season}/T{side}{num:06d}.HTM"

# HTML report parsing: <td attrs>text</td> without nested <td> (tempered regex), "elapsed / remaining" times
TD = re.compile(r"<td([^>]*)>((?:(?!<td\b).)*?)</td>", re.S | re.I)
TIME = re.compile(r"^(\d+):(\d\d)\s*/\s*\d+:\d\d$")


def fetch(g):
    """Uncached fetch of (play-by-play, shift chart rows, boxscore) for game g (quick inspection only)."""
    get = lambda u: requests.get(u.format(g=g), timeout=20).json()
    return get(PBP), get(SHIFTS)["data"], get(BOX)


def cget(url, path, sess, tries=4):
    """GET `url` with an on-disk gzip cache at `path`.

    - If `path` exists, return its content without any network call.
    - Otherwise retry up to `tries` times with exponential backoff (1, 2, 4, ... s).
    - HTTP 404 -> None (game does not exist). Other failures -> RuntimeError.
    - A short sleep after each successful download keeps the request rate polite.
    """
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))
    for k in range(tries):
        try:
            r = sess.get(url, timeout=20)
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                js = r.json()
                path.write_bytes(gzip.compress(json.dumps(js).encode()))
                time.sleep(0.15)
                return js
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    raise RuntimeError(url)


def _fetch_api(g, sess):
    """(pbp, shift rows, boxscore) from the APIs; ValueError("empty shift chart") if the shift API is empty."""
    raw = config.raw_dir()
    p = raw / f"{g}_pbp.json.gz"
    pbp = cget(PBP.format(g=g), p, sess)
    if pbp is None or pbp.get("gameState") not in ("OFF", "FINAL"):
        p.unlink(missing_ok=True)
        return None
    p_sh = raw / f"{g}_sh.json.gz"
    sh = cget(SHIFTS.format(g=g), p_sh, sess)["data"]
    if not sh:
        p_sh.unlink(missing_ok=True)
        raise ValueError("empty shift chart")
    box = cget(BOX.format(g=g), raw / f"{g}_box.json.gz", sess)
    return pbp, sh, box


def html_shifts(g, pbp, sess):
    """Shifts of game g from the NHL HTML time-on-ice reports (TH = home, TV = visitors),
    in the same format as the shift-chart API rows (so shifts_df works unchanged).

    Players are identified by (team, sweater number) -> playerId via pbp['rosterSpots'].
    Pages are cached as raw/{g}_TH.html.gz / raw/{g}_TV.html.gz. Returns [] if a page is unavailable.
    """
    season = f"{g // 1000000}{g // 1000000 + 1}"
    num = {(r["teamId"], int(r["sweaterNumber"])): r["playerId"] for r in pbp["rosterSpots"]}
    rows = []
    for side, team in (("H", pbp["homeTeam"]["id"]), ("V", pbp["awayTeam"]["id"])):
        path = config.raw_dir() / f"{g}_T{side}.html.gz"
        if path.exists():
            html = gzip.decompress(path.read_bytes()).decode("utf-8", "replace")
        else:
            resp = sess.get(TOI_URL.format(season=season, side=side, num=g % 1000000), timeout=20)
            if resp.status_code != 200:
                return []
            html = resp.content.decode("utf-8", "replace")
            path.write_bytes(gzip.compress(html.encode()))
        # all table cells as (attributes, plain text)
        cells = [(a, re.sub(r"<[^>]+>|&nbsp;", " ", t).strip()) for a, t in TD.findall(html)]
        pid, i = None, 0
        while i < len(cells):
            attrs, txt = cells[i]
            if "playerHeading" in attrs:                     # e.g. "97 MCDAVID, CONNOR"
                m = re.match(r"(\d+)\s", txt)
                pid = num.get((team, int(m.group(1)))) if m else None
                i += 1
                continue
            # shift row: shift #, period, start (elapsed / remaining), end (elapsed / remaining), duration, event
            if pid is not None and txt.isdigit() and i + 4 < len(cells):
                per, ms, me = cells[i + 1][1], TIME.match(cells[i + 2][1]), TIME.match(cells[i + 3][1])
                if ms and me and (per.isdigit() or per == "OT"):
                    rows.append(dict(playerId=pid, teamId=team, typeCode=517, duration=cells[i + 4][1],
                                     period=4 if per == "OT" else int(per),
                                     startTime=f"{int(ms.group(1))}:{ms.group(2)}",
                                     endTime=f"{int(me.group(1))}:{me.group(2)}"))
                    i += 6
                    continue
            i += 1
    return rows


def fetch_cached(g, sess):
    """Return (pbp, shift rows, boxscore) for game g, using the disk cache.

    Returns None if the game does not exist or is not final yet (nothing cached).
    If the shift API has no rows, the shifts are rebuilt from the HTML TOI reports;
    raises ValueError("empty shift chart (API and HTML)") if both are unavailable.
    """
    try:
        return _fetch_api(g, sess)
    except ValueError as e:
        if "empty shift chart" not in str(e):
            raise
        raw = config.raw_dir()
        pbp = cget(PBP.format(g=g), raw / f"{g}_pbp.json.gz", sess)
        sh = html_shifts(g, pbp, sess)
        if not sh:
            raise ValueError("empty shift chart (API and HTML)")
        box = cget(BOX.format(g=g), raw / f"{g}_box.json.gz", sess)
        return pbp, sh, box


def iter_pbp(year):
    """Yield (game ID, play-by-play JSON) for every cached regular-season game of `year`."""
    for f in config.raw_dir().glob(f"{year}02*_pbp.json.gz"):
        yield int(f.name.split("_")[0]), json.loads(gzip.decompress(f.read_bytes()))
