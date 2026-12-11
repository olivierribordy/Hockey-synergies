"""One-call loaders for the final model, with every expensive fit cached on disk.

    F = workflow.final_model(YEARS, tag="2026-11-27")
    F["mfit"], F["ppfit"], F["finfit"], F["s"], F["names"], F["fin"], F["gk"], F["ppo"], F["pkd"], F["pen"]

finfit: goalies with the descriptive penalty (current-season value); finfit_fx: predictive penalty, to pass to
project.inputs_final for projections.

Change `tag` (e.g. to today's date) after adding games or refitting xG: a new tag means new cache entries.
"""
from .config import prior_tag
from . import cache, finishing, fm, meta, penalties, special


def final_model(years, tag, k=4, mu_rel=0.8, refresh=False, verbose=False, prior=True):
    """Final 5v5 model (log link + chemistry, with the age / rookie prior if prior=True), finishing / goalies,
    PP / PK and penalties on all `years`."""
    names = cache.memo(f"names_{tag}", meta.names, years, refresh=refresh)
    info = None
    if prior:
        info = cache.memo(f"info_{tag}", lambda ids: meta.player_info(sorted(ids)), list(names), refresh=refresh)
    mfit = cache.memo(f"mfit{'_prior' + prior_tag() if prior else ''}_{tag}", fm.fit_ll_fm, years, k=k, mu_rel=mu_rel,
                      verbose=verbose, info=info, refresh=refresh)
    s = finishing.shots_with_goalies(years)
    finfit = cache.memo(f"fin_g_{tag}", finishing.fit_finishing, s, refresh=refresh)            # descriptive
    finfit_fx = cache.memo(f"fin_gfx_{tag}", finishing.fit_finishing, s, *finishing.L_FIN,
                           *finishing.L_FIN_G_FX, refresh=refresh)                                # predictive
    s = finishing.attach_effects(s, finfit["phi"], finfit["gam"])
    fin, gk = finishing.season_tables(s, names)
    ppfit = cache.memo(f"pp{prior_tag() if prior else ''}_{tag}", special.fit_pp, years, mfit["eff"], refresh=refresh)
    ppo, pkd = special.pp_tables(ppfit, mfit["eff"], names)
    pos = cache.memo(f"pos_{tag}", meta.positions, years, refresh=refresh)
    penfit = cache.memo(f"pen_{tag}", penalties.fit_all, years, pos, names, refresh=refresh)
    return dict(mfit=mfit, names=names, pos=pos, info=info, s=s, finfit=finfit, finfit_fx=finfit_fx, fin=fin, gk=gk, ppfit=ppfit, ppo=ppo, pkd=pkd,
                penfit=penfit, pen=penfit["table"])


def season_model(S, tag, names, pos, info=None, k=4, mu_rel=0.8, l0=None, refresh=False):
    """Season-only model: every component fitted on season S alone (no link to earlier seasons, no aging),
    shrunk only toward the league mean (and, with info, the season's own rookie / usage prior). Ratings say how
    well players played this season, net of teammates, opponents and luck (xG, shrunk finishing and goaltending),
    rather than the dynamic model's best estimate of their current talent. Returns the final_model keys plus
    board = value.pace_board of S (goals above average, centred by position) and gk (goalies).
    l0: level penalty of the 5v5 fit; one season alone needs far more than the dynamic model's (pick it with
    evaluate.season_l0_cv). None: the dynamic model's value (under-shrunk for a single season)."""
    from . import value
    ys = [S]
    lt = "" if l0 is None else f"_l0{l0:g}"
    mfit = cache.memo(f"season_mfit{prior_tag() if info is not None else ''}{lt}_{S}_{tag}", fm.fit_ll_fm, ys, k=k,
                      mu_rel=mu_rel, info=info, l0=l0, refresh=refresh)
    s = finishing.shots_with_goalies(ys)
    finfit = cache.memo(f"season_fin_{S}_{tag}", finishing.fit_finishing, s, refresh=refresh)
    s = finishing.attach_effects(s, finfit["phi"], finfit["gam"])
    fin, gk = finishing.season_tables(s, names)
    ppfit = cache.memo(f"season_pp{prior_tag() if info is not None else ''}{lt}_{S}_{tag}", special.fit_pp, ys,
                       mfit["eff"], refresh=refresh)
    ppo, pkd = special.pp_tables(ppfit, mfit["eff"], names)
    penfit = cache.memo(f"season_pen_{S}_{tag}", penalties.fit_all, ys, pos, names, refresh=refresh)
    board = value.pace_board(S, mfit, ppo, pkd, fin, pos, names, penfit["table"])
    return dict(mfit=mfit, s=s, finfit=finfit, fin=fin, gk=gk, ppfit=ppfit, ppo=ppo, pkd=pkd, penfit=penfit,
                pen=penfit["table"], board=board)
