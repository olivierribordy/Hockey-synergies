"""One-call loaders for the final model, with every expensive fit cached on disk.

    F = workflow.final_model(YEARS, tag="2026-11-27")
    F["mfit"], F["ppfit"], F["finfit"], F["s"], F["names"], F["fin"], F["gk"], F["ppo"], F["pkd"], F["pen"]

Change `tag` (e.g. to today's date) after adding games or refitting xG: a new tag means new cache entries.
"""
from . import cache, finishing, fm, meta, penalties, special


def final_model(years, tag, k=4, mu_rel=0.8, refresh=False, verbose=False):
    """Final 5v5 model (log link + chemistry), finishing / goalies and PP / PK on all `years`."""
    mfit = cache.memo(f"mfit_{tag}", fm.fit_ll_fm, years, k=k, mu_rel=mu_rel, verbose=verbose, refresh=refresh)
    names = cache.memo(f"names_{tag}", meta.names, years, refresh=refresh)
    s = finishing.shots_with_goalies(years)
    finfit = cache.memo(f"fin_{tag}", finishing.fit_finishing, s, refresh=refresh)
    s = finishing.attach_effects(s, finfit["phi"], finfit["gam"])
    fin, gk = finishing.season_tables(s, names)
    ppfit = cache.memo(f"pp_{tag}", special.fit_pp, years, mfit["eff"], refresh=refresh)
    ppo, pkd = special.pp_tables(ppfit, mfit["eff"], names)
    pos = cache.memo(f"pos_{tag}", meta.positions, years, refresh=refresh)
    penfit = cache.memo(f"pen_{tag}", penalties.fit_all, years, pos, names, refresh=refresh)
    return dict(mfit=mfit, names=names, pos=pos, s=s, finfit=finfit, fin=fin, gk=gk, ppfit=ppfit, ppo=ppo, pkd=pkd,
                penfit=penfit, pen=penfit["table"])
