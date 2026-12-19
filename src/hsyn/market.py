"""Prospective comparison with betting lines (2026-27 season, from Dec. 2026).

Protocol, fixed before the first prediction:
  * Lines: one or more sportsbooks (the same ones every day), two-way moneyline (overtime and shootout included),
    copied once per game day at 11:00 (Toronto time), before any game starts; they go into odds.csv in the data folder (columns date, home, away, odds_home, odds_away, book, taken_at;
    odds in American or decimal format).
  * Predictions: `predict_day` is run the same day, before the first game; it appends to predictions.csv in the data
    folder (one row per game, with the time it was made). Ratings are refitted daily (from Dec. 19; weekly before) on the season's games so far
    (`refit_every` days); lineups come from each team's last game (coach mode).
  * Overtime and shootout: won in proportion to the teams' scoring rates (rule fixed on Dec. 18, before any game
    was scored; p_model is recomputed from lam_home / lam_away at scoring, so the first day follows it too).
  * Secondary analysis (declared Dec. 18, before any game was scored): the same tests against each book's latest
    snapshot (evening lines when taken), score(latest=True).
  * Data: the current season is refreshed every morning before predicting (refresh_current), from Dec. 19.
    Dec. 18 was predicted on data frozen at Dec. 8: the scored test starts on Dec. 19, score(min_date="2026-12-19")
    (decided Dec. 18, while that day's games were in progress).
  * Near-equal-information analysis (declared Dec. 18): after each game day, predict_with_starters recomputes that
    morning's prediction with the actual starting goalies; scored against the evening lines,
    score(latest=True, starters=True).
  * Scoring, at the end of the regular season: market probabilities with the margin removed proportionally, per
    book; the primary market is the consensus, the mean of the morning books' margin-free probabilities on each game
    (evening snapshots, books named '..._close', are scored separately);
    log-loss of market, model and their paired difference; and the blend test, a logistic regression of the
    home-win outcome on logit(market) and logit(model): a positive model coefficient means the model holds
    information the market does not price.
"""
import datetime as dt
import os

import numpy as np
import pandas as pd

from . import cache, config
from scipy.stats import skellam
from .meta import season_scores
from .project import TeamModel, inputs_inseason, schedule

S_CUR = 2026


def _path(name):
    return os.path.join(config.data_dir(), name)


def implied(odds):
    """Decimal odds from American (|x| >= 100) or decimal (1 < x < 100)."""
    o = np.asarray(odds, dtype=float)
    return np.where(np.abs(o) >= 100, np.where(o > 0, 1 + o / 100, 1 + 100 / np.abs(o)), o)


ODDS_COLS = ["date", "home", "away", "odds_home", "odds_away", "book", "taken_at"]


def add_lines(lines, book, date=None, taken_at=None):
    """Append the day's lines to odds.csv (created if missing). lines: list of (home, away, odds_home, odds_away),
    NHL abbreviations, American or decimal odds. date and taken_at default to now."""
    now = dt.datetime.now()
    date = pd.Timestamp(date or now.date()).strftime("%Y-%m-%d")
    new = pd.DataFrame([(date, h.upper(), a.upper(), oh, oa, book, taken_at or now.strftime("%H:%M"))
                        for h, a, oh, oa in lines], columns=ODDS_COLS)
    sch = schedule(S_CUR)
    known = set(zip(sch.date, sch.home, sch.away))
    bad = [(h, a) for d, h, a in zip(new.date, new.home, new.away) if (d, h, a) not in known]
    if bad:
        raise ValueError(f"not on the schedule for {date} as (home, away): {bad}")
    f = _path("odds.csv")
    old = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=ODDS_COLS)
    k = ["date", "home", "away", "book"]
    dup = old.merge(new[k], on=k)
    if len(dup):
        print(f"already recorded for {book} (kept the first lines):", list(zip(dup.home, dup.away)))
        new = new[~new.set_index(k).index.isin(dup.set_index(k).index)]
    (pd.concat([old, new], ignore_index=True) if len(old) else new).to_csv(f, index=False)
    print(f"{len(new)} games added to {f}")
    return new


TEAMS = {"anaheimducks": "ANA", "bostonbruins": "BOS", "buffalosabres": "BUF", "calgaryflames": "CGY",
         "carolinahurricanes": "CAR", "chicagoblackhawks": "CHI", "coloradoavalanche": "COL",
         "columbusbluejackets": "CBJ", "dallasstars": "DAL", "detroitredwings": "DET", "edmontonoilers": "EDM",
         "floridapanthers": "FLA", "losangeleskings": "LAK", "minnesotawild": "MIN", "montrealcanadiens": "MTL",
         "nashvillepredators": "NSH", "newjerseydevils": "NJD", "newyorkislanders": "NYI", "newyorkrangers": "NYR",
         "ottawasenators": "OTT", "philadelphiaflyers": "PHI", "pittsburghpenguins": "PIT", "sanjosesharks": "SJS",
         "seattlekraken": "SEA", "stlouisblues": "STL", "tampabaylightning": "TBL", "torontomapleleafs": "TOR",
         "utahmammoth": "UTA", "utahhockeyclub": "UTA", "vancouvercanucks": "VAN", "vegasgoldenknights": "VGK",
         "washingtoncapitals": "WSH", "winnipegjets": "WPG"}
KEY_FILE = os.path.expanduser("~/.config/hsyn/odds_api_key")


def _abbr(name):
    import unicodedata
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return TEAMS.get("".join(ch for ch in s if ch.isalpha()))


def _api_key():
    k = os.environ.get("ODDS_API_KEY")
    if not k and os.path.exists(KEY_FILE):
        k = open(KEY_FILE).read().strip()
    if not k:
        raise RuntimeError(f"no API key: set ODDS_API_KEY or write it to {KEY_FILE}")
    return k


def fetch_lines(snapshot="morning", regions="ca", peek=False):
    """Moneylines of today's NHL games not started yet, every book The Odds API returns, appended to odds.csv
    (book name + '_close' for the evening snapshot). One call, about one credit per region.
    peek=True: return every upcoming game and book the API lists (any date), write nothing."""
    import requests
    r = requests.get("https://api.the-odds-api.com/v4/sports/icehockey_nhl/odds",
                     params=dict(apiKey=_api_key(), regions=regions, markets="h2h", oddsFormat="decimal"), timeout=30)
    r.raise_for_status()
    print("credits used / remaining:", r.headers.get("x-requests-used"), "/", r.headers.get("x-requests-remaining"))
    now = pd.Timestamp.now(tz="America/Toronto")
    today = now.strftime("%Y-%m-%d")
    by_book, seen = {}, []
    for ev in r.json():
        start = pd.Timestamp(ev["commence_time"]).tz_convert("America/Toronto")
        if peek:
            for bk in ev.get("bookmakers", []):
                seen.append(dict(start=start.strftime("%Y-%m-%d %H:%M"), home=ev["home_team"], away=ev["away_team"],
                                 book=bk["title"]))
            continue
        if start.strftime("%Y-%m-%d") != today or start <= now:
            continue
        h, a = _abbr(ev["home_team"]), _abbr(ev["away_team"])
        if h is None or a is None:
            print("unknown team name:", ev["home_team"], "/", ev["away_team"])
            continue
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                if mk["key"] != "h2h":
                    continue
                pr = {_abbr(o["name"]): o["price"] for o in mk["outcomes"]}
                if h in pr and a in pr:
                    name = bk["title"] + ("_close" if snapshot == "close" else "")
                    by_book.setdefault(name, []).append((h, a, pr[h], pr[a]))
    if peek:
        return pd.DataFrame(seen)
    out = []
    for name, lines in sorted(by_book.items()):
        try:
            out.append(add_lines(lines, name, date=today, taken_at=now.strftime("%H:%M")))
        except ValueError as err:
            print(f"{name}: {err}")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=ODDS_COLS)


def p_home_win_ot(lh, la):
    """Home-win probability with overtime and shootout: regulation win + P(tie) * lh / (lh + la), i.e. the extra
    period is won in proportion to the teams' scoring rates (as in project.simulate), not a coin flip."""
    lh, la = np.asarray(lh, float), np.asarray(la, float)
    return skellam.sf(0, lh, la) + skellam.pmf(0, lh, la) * lh / (lh + la)


def refresh_current(years, data_version, S=None):
    """Bring the current season's data up to date for the daily predictions: process every final game of S
    (pipeline.run_season; raw files already downloaded are read from disk), refit the xG model on `years` (as in
    notebook 01) and write xG to S's shots and stints only, then rebuild the shot table with goalies.
    Earlier seasons' files and every model cached under `data_version` are untouched. Returns the new shot table."""
    from . import pipeline, xg
    from .finishing import shots_with_goalies
    S = S_CUR if S is None else S
    sch = schedule(S, refresh=True)
    done = sch.index[sch.state.isin(["OFF", "FINAL"])]
    pipeline.run_season(S, n_games=int(done.max()) % 10_000)     # games after the last final one are not requested
    _, fitted = xg.fit_xg(years, write=False)            # same xG model as notebook 01, refitted (minutes)
    x = fitted[fitted.game // 1_000_000 == S]               # only the current season is written back
    allx = pd.read_parquet(config.path("shots_x.parquet"))
    allx = pd.concat([allx[allx.game // 1_000_000 != S], x[[c for c in allx.columns if c in x.columns]]],
                     ignore_index=True)
    allx.to_parquet(config.path("shots_x.parquet"))
    agg = x.groupby(["game", "stint", "side"])[["p", "xg"]].sum().unstack("side", fill_value=0)
    agg.columns = [f"{v}{sd}" for v, sd in agg.columns]
    st = pd.read_parquet(config.path(f"stints_{S}.parquet")).merge(agg.reset_index(), on=["game", "stint"], how="left")
    st[["pH", "pA", "xgH", "xgA"]] = st[["pH", "pA", "xgH", "xgA"]].fillna(0)
    st.to_parquet(config.path(f"stints_x_{S}.parquet"))
    print(f"season {S}: {st.game.nunique()} games, last {st.game.max()}")
    return shots_with_goalies(years)


def _model_for(date, s, pos, info, refit_every, chemistry):
    """The TeamModel a prediction for `date` uses (ratings up to the refit date, games played before `date`)."""
    sch = schedule(S_CUR, refresh=True)
    played = season_scores(S_CUR)
    played = played[played.index.isin(sch.index[sch.date < date])].sort_index()
    d0 = pd.Timestamp(date)
    refit = d0 - pd.Timedelta(days=(d0 - pd.Timestamp("2026-12-14")).days % refit_every)
    upto = int(sch.index[(sch.date < refit.strftime("%Y-%m-%d")) & sch.index.isin(played.index)].max())
    inp = cache.memo(f"market_inp{config.prior_tag()}_{S_CUR}_{upto}_{int(chemistry)}",
                     lambda: inputs_inseason(S_CUR, s, upto, chemistry=chemistry, pos=pos, info=info))
    return TeamModel(S_CUR, inp, played, s), sch, upto


def predict_with_starters(date, s=None, pos=None, info=None, refit_every=1, chemistry=True):
    """After the games of `date`: the same prediction as predict_day (ratings and lineups as of that morning), with
    each team's ACTUAL starting goalie in place of the mixture over recent starts. Information available before
    puck drop (starters are announced), so it is compared with the evening lines. Appended to
    predictions_starters.csv."""
    import copy
    from .evaluate import starters
    date = pd.Timestamp(date).strftime("%Y-%m-%d")
    stt = starters(S_CUR)
    sch0 = schedule(S_CUR, refresh=True)
    day = sch0.index[sch0.date == date]
    if not (day.isin(stt[1].index) & day.isin(stt[0].index)).any():     # check before the (long) model fit
        print(f"no finished games with starters on {date} (data refreshed?)")
        return pd.DataFrame()
    model, sch, upto = _model_for(date, s, pos, info, refit_every, chemistry)
    games = sch[sch.date == date]
    gam, cen = model.inp["gam"], model._cen["G"]
    rows_ = []
    for g, h, a in zip(games.index, games.home, games.away):
        if g not in stt[1].index or g not in stt[0].index:
            continue
        m = copy.copy(model)
        m.G = model.G.copy()
        gh, ga = int(stt[1][g]), int(stt[0][g])
        m.G[h], m.G[a] = np.exp(-gam.get(gh, 0.0)) / cen, np.exp(-gam.get(ga, 0.0)) / cen
        lh, la = m.lam(h, a)
        rows_.append(dict(game=g, date=date, home=h, away=a, goalie_home=gh, goalie_away=ga,
                          lam_home=lh, lam_away=la, p_model=float(p_home_win_ot(lh, la)), fit_upto=upto,
                          made_at=dt.datetime.now().strftime("%Y-%m-%d %H:%M")))
    out = pd.DataFrame(rows_)
    if out.empty:
        print(f"no finished games with starters on {date} (data refreshed?)")
        return out
    f = _path("predictions_starters.csv")
    old = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=out.columns)
    out = out[~out.game.isin(old.game)]
    (pd.concat([old, out], ignore_index=True) if len(old) else out).to_csv(f, index=False)
    return out


def predict_day(date=None, s=None, pos=None, info=None, refit_every=1, chemistry=True):
    """Home-win probabilities (overtime included) of the games of `date` (default: today); appended to
    predictions.csv. Ratings use the season's games up to the refit date (every `refit_every` days)."""
    date = pd.Timestamp(date or dt.date.today()).strftime("%Y-%m-%d")
    model, sch, upto = _model_for(date, s, pos, info, refit_every, chemistry)
    today = sch[sch.date == date]
    if today.empty:
        print(f"no games on {date}")
        return pd.DataFrame()
    lam = np.array([model.lam(h, a) for h, a in zip(today.home, today.away)])
    out = pd.DataFrame(dict(game=today.index, date=date, home=today.home.values, away=today.away.values,
                            p_model=p_home_win_ot(lam[:, 0], lam[:, 1]), lam_home=lam[:, 0], lam_away=lam[:, 1],
                            fit_upto=upto, made_at=dt.datetime.now().strftime("%Y-%m-%d %H:%M")))
    f = _path("predictions.csv")
    old = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=out.columns)
    if old.game.isin(out.game).any():
        print("already predicted (kept the first prediction):", sorted(old.game[old.game.isin(out.game)]))
        out = out[~out.game.isin(old.game)]
    (pd.concat([old, out], ignore_index=True) if len(old) else out).to_csv(f, index=False)
    return out


def compare(date=None, book=None, latest=True):
    """Market vs model, game by game, for `date` (default: today): win probabilities in %, margin removed.
    book=None: consensus of the books, each at its latest snapshot for the game (evening if taken, else morning;
    latest=False: morning only, as in the scored test). book='...': that book or snapshot only
    (e.g. 'Mise-o-jeu (CA - QC)' or 'Mise-o-jeu (CA - QC)_close'). Descriptive: score() always uses the morning."""
    date = pd.Timestamp(date or dt.date.today()).strftime("%Y-%m-%d")
    pr = pd.read_csv(_path("predictions.csv"))
    pr = pr[pr.date == date].copy()
    pr["p_model"] = p_home_win_ot(pr.lam_home, pr.lam_away)
    od = pd.read_csv(_path("odds.csv"))
    od = od[od.date == date]
    if book:
        od = od[od.book == book]
    else:
        od = od.assign(late=od.book.str.endswith("_close"), base=od.book.str.replace("_close$", "", regex=True))
        if latest:      # per (game, book): the evening snapshot when there is one
            od = od.sort_values("late").groupby(["home", "away", "base"], as_index=False).last()
        else:
            od = od[~od.late]
    snaps = "evening" if book and book.endswith("_close") else ("latest" if latest and not book else "morning")
    od["dh"], od["da"] = implied(od.odds_home), implied(od.odds_away)
    od["p"] = (1 / od.dh) / (1 / od.dh + 1 / od.da)
    m = od.groupby(["home", "away"]).agg(p_market=("p", "mean"), p_min=("p", "min"), p_max=("p", "max"),
                                         books=("p", "size")).reset_index()
    df = pr.merge(m, on=["home", "away"], how="left")
    out = pd.DataFrame({"game": df.away + " @ " + df.home,
                        "home % (market)": 100 * df.p_market, "home % (model)": 100 * df.p_model,
                        "model - market": 100 * (df.p_model - df.p_market),
                        "books range": [f"{100 * a:.0f}-{100 * b:.0f}" for a, b in zip(df.p_min, df.p_max)],
                        "books": df.books,
                        "goals exp. (home-away)": [f"{h:.2f}-{a:.2f}" for h, a in zip(df.lam_home, df.lam_away)]})
    print(f"{date}: market = {book or 'consensus'} ({snaps} lines)")
    return out.reindex(out["model - market"].abs().sort_values(ascending=False).index).round(1).reset_index(drop=True)


def score(min_date=None, book=None, latest=False, starters=False):
    """Join predictions, lines and results; log-losses, paired difference and blend test against one book, or (default)
    the consensus of the books. Returns (summary, per-game table, per-book table).
    latest=False (primary, pre-registered): morning lines. latest=True (secondary, declared Dec. 18 before any game
    was scored): each book's latest snapshot per game (evening if taken, else morning).
    starters=True: the model's predictions with the actual starting goalies (predictions_starters.csv); use with
    latest=True for the near-equal-information comparison."""
    import statsmodels.api as sm
    pr = pd.read_csv(_path("predictions_starters.csv" if starters else "predictions.csv"))
    pr["p_model"] = p_home_win_ot(pr.lam_home, pr.lam_away)     # same rule for every row, whenever predicted
    od = pd.read_csv(_path("odds.csv"))
    od["dh"], od["da"] = implied(od.odds_home), implied(od.odds_away)
    od["margin"] = 1 / od.dh + 1 / od.da - 1
    od["p"] = (1 / od.dh) / (1 / od.dh + 1 / od.da)
    sc = season_scores(S_CUR)
    logit = lambda p: np.log(p / (1 - p))

    def evaluate(mk):
        df = pr.merge(mk, on=["date", "home", "away"], how="inner")
        df = df[df.game.isin(sc.index)].copy()
        if min_date:
            df = df[df.date >= min_date]
        df["y"] = (sc.loc[df.game, "hs"].values > sc.loc[df.game, "as_"].values).astype(float)
        ll = lambda p: -(df.y * np.log(p) + (1 - df.y) * np.log(1 - p))
        df["ll_market"], df["ll_model"] = ll(df.p_market), ll(df.p_model)
        d = df.ll_model - df.ll_market
        X = sm.add_constant(pd.DataFrame(dict(market=logit(df.p_market), model=logit(df.p_model))))
        b = sm.Logit(df.y, X).fit(disp=0)
        return pd.Series(dict(n=len(df), mean_margin=df.margin.mean(), ll_market=df.ll_market.mean(),
                              ll_model=df.ll_model.mean(), d_ll=d.mean(), d_ll_se=d.std() / np.sqrt(len(d)),
                              corr_probs=np.corrcoef(df.p_market, df.p_model)[0, 1],
                              blend_market=b.params["market"], blend_market_se=b.bse["market"],
                              blend_model=b.params["model"], blend_model_se=b.bse["model"])), df

    books = {bk: g.rename(columns={"p": "p_market"})[["date", "home", "away", "p_market", "margin"]]
             for bk, g in od.groupby("book")}
    od["late"] = od.book.str.endswith("_close")
    od["base"] = od.book.str.replace("_close$", "", regex=True)
    use = (od.sort_values("late").groupby(["date", "home", "away", "base"], as_index=False).last() if latest
           else od[~od.late])
    cons = (use.groupby(["date", "home", "away"]).agg(p_market=("p", "mean"), margin=("margin", "mean"))
            .reset_index())
    per_book = pd.DataFrame({bk: evaluate(m)[0] for bk, m in books.items()}).T
    res, df = evaluate(books[book] if book else cons)
    return res, df, per_book
