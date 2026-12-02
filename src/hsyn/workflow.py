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
