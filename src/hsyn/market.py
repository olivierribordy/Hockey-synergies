"""Prospective comparison with betting lines (2026-27 season, from Dec. 2026).

Protocol, fixed before the first prediction:
  * Lines: one or more sportsbooks (the same ones every day), two-way moneyline (overtime and shootout included),
    copied once per game day at 11:00 (Toronto time), before any game starts; they go into odds.csv in the data folder (columns date, home, away, odds_home, odds_away, book, taken_at;
    odds in American or decimal format).
  * Predictions: `predict_day` is run the same day, before the first game; it appends to predictions.csv in the data
    folder (one row per game, with the time it was made). Ratings are refitted weekly on the season's games so far
    (`refit_every` days); lineups come from each team's last game (coach mode).
  * Scoring, at the end of the regular season: market probabilities with the margin removed proportionally, per
    book; the primary market is the consensus, the mean of the books' margin-free probabilities on each game;
    log-loss of market, model and their paired difference; and the blend test, a logistic regression of the
    home-win outcome on logit(market) and logit(model): a positive model coefficient means the model holds
    information the market does not price.
"""
import datetime as dt
import os

import numpy as np
import pandas as pd

from . import cache, config
from .evaluate import p_home_win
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
    pd.concat([old, new], ignore_index=True).to_csv(f, index=False)
    print(f"{len(new)} games added to {f}")
    return new


def predict_day(date=None, s=None, pos=None, info=None, refit_every=7, chemistry=True):
    """Home-win probabilities (overtime included) of the games of `date` (default: today); appended to
    predictions.csv. Ratings use the season's games up to the last Monday-aligned refit date before `date`."""
    date = pd.Timestamp(date or dt.date.today()).strftime("%Y-%m-%d")
    sch = schedule(S_CUR, refresh=True)
    today = sch[sch.date == date]
    if today.empty:
        print(f"no games on {date}")
        return pd.DataFrame()
    played = season_scores(S_CUR)
    played = played[played.index.isin(sch.index[sch.date < date])].sort_index()
    d0 = pd.Timestamp(date)
    refit = d0 - pd.Timedelta(days=(d0 - pd.Timestamp("2026-12-14")).days % refit_every)
    upto_games = sch.index[(sch.date < refit.strftime("%Y-%m-%d")) & sch.index.isin(played.index)]
    upto = int(upto_games.max())
    inp = cache.memo(f"market_inp{config.prior_tag()}_{S_CUR}_{upto}_{int(chemistry)}",
                     lambda: inputs_inseason(S_CUR, s, upto, chemistry=chemistry, pos=pos, info=info))
    model = TeamModel(S_CUR, inp, played, s)
    lam = np.array([model.lam(h, a) for h, a in zip(today.home, today.away)])
    out = pd.DataFrame(dict(game=today.index, date=date, home=today.home.values, away=today.away.values,
                            p_model=p_home_win(lam[:, 0], lam[:, 1]), lam_home=lam[:, 0], lam_away=lam[:, 1],
                            fit_upto=upto, made_at=dt.datetime.now().strftime("%Y-%m-%d %H:%M")))
    f = _path("predictions.csv")
    old = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=out.columns)
    if old.game.isin(out.game).any():
        print("already predicted (kept the first prediction):", sorted(old.game[old.game.isin(out.game)]))
        out = out[~out.game.isin(old.game)]
    pd.concat([old, out], ignore_index=True).to_csv(f, index=False)
    return out


def score(min_date=None, book=None):
    """Join predictions, lines and results; log-losses, paired difference and blend test against one book, or (default)
    the consensus of all books. Returns (summary, per-game table, per-book table)."""
    import statsmodels.api as sm
    pr = pd.read_csv(_path("predictions.csv"))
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
    cons = (od.groupby(["date", "home", "away"]).agg(p_market=("p", "mean"), margin=("margin", "mean"))
            .reset_index())
    per_book = pd.DataFrame({bk: evaluate(m)[0] for bk, m in books.items()}).T
    res, df = evaluate(books[book] if book else cons)
    return res, df, per_book
