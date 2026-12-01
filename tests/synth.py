"""Small synthetic dataset in the package's file layout (stints_x_{y}.parquet, shots_x.parquet, raw pbp),
used by the smoke tests. Players have latent offence / defence / finishing talents."""
import gzip, json, pathlib, sys
import numpy as np, pandas as pd

def make(root, seasons=(2021, 2022, 2023), n_teams=8, n_games=56, seed=0, chem=0.0, fade=1.0, midseason=0):
    rng = np.random.default_rng(seed)
    root = pathlib.Path(root); (root / "raw").mkdir(parents=True, exist_ok=True)
    teams = [f"T{i}" for i in range(n_teams)]
    # rosters: persistent players with some movement across seasons
    pid = iter(range(8_000_000, 9_000_000))
    rost = {t: dict(F=[next(pid) for _ in range(12)], D=[next(pid) for _ in range(6)], G=[next(pid) for _ in range(2)])
            for t in teams}
    talent, style = {}, {}
    shots_all = []
    for y in seasons:
        # a few moves per season
        for _ in range(4):
            a, b = rng.choice(teams, 2, replace=False)
            i, j = rng.integers(12), rng.integers(12)
            rost[a]["F"][i], rost[b]["F"][j] = rost[b]["F"][j], rost[a]["F"][i]
        for t in teams:
            for p in rost[t]["F"] + rost[t]["D"] + rost[t]["G"]:
                talent.setdefault(p, rng.normal(0, .15, 3))
                style[p] = (fade * style[p] + np.sqrt(1 - fade ** 2) * rng.normal(0, chem, 2)) if p in style \
                    else rng.normal(0, chem, 2)
        S, SH = [], []
        for k in range(1, n_games + 1):
            if midseason and k == n_games // 2:             # in-season trades (separate RNG: other data unchanged)
                r2 = np.random.default_rng(seed + 1000 + y)
                for _ in range(midseason):
                    a_, b_ = r2.choice(teams, 2, replace=False)
                    i, j = r2.integers(12), r2.integers(12)
                    rost[a_]["F"][i], rost[b_]["F"][j] = rost[b_]["F"][j], rost[a_]["F"][i]
            g = int(f"{y}02{k:04d}")
            h, a = rng.choice(teams, 2, replace=False)
            t, rows, score = 0, [], 0
            stint = 0
            while t < 3600:
                dur = int(rng.integers(5, 60))
                st = dict(game=g, stint=stint, start=t, end=t + dur, dur=dur)
                pp = rng.random()
                nH, nA = 5, 5
                if pp < .08: nH, nA = 5, 4
                elif pp < .16: nH, nA = 4, 5
                elif pp < .17: nH, nA = 5, 3
                elif pp < .18: nH, nA = 4, 3
                def pick(team, n):
                    f = list(rng.choice(rost[team]["F"][:9 if rng.random() < .8 else 12], 3 if n >= 4 else 2, replace=False))
                    d = list(rng.choice(rost[team]["D"], 2 if n >= 5 else (n - len(f)) if n - len(f) > 0 else 1, replace=False))
                    out = (f + d)[:n]
                    while len(out) < n: out.append(rost[team]["F"][len(out) + 3])
                    return sorted(int(x) for x in out)
                H, A = pick(h, nH), pick(a, nA)
                HG = [int(rost[h]["G"][0 if g % 3 else 1])]; AG = [int(rost[a]["G"][0 if g % 4 else 1])]
                if t > 3500 and rng.random() < .3: AG = []
                st.update(H=H, A=A, HG=HG, AG=AG, nH=len(H), nA=len(A))
                syn = lambda on: sum(style[a] @ style[b] for x_, a in enumerate(on) for b in on[x_ + 1:])
                lamH = dur / 3600 * 2.6 * np.exp(sum(talent[p][0] for p in H) - sum(talent[p][1] for p in A) + syn(H)) * (1.6 if nH > nA else (.4 if nH < nA else 1))
                lamA = dur / 3600 * 2.4 * np.exp(sum(talent[p][0] for p in A) - sum(talent[p][1] for p in H) + syn(A)) * (1.6 if nA > nH else (.4 if nA < nH else 1))
                gcount = {"H": 0, "A": 0}
                for side, lam, on, gl in (("H", lamH, H, AG), ("A", lamA, A, HG)):
                    nsh = rng.poisson(lam * 12)
                    for _ in range(nsh):
                        p = float(np.clip(rng.beta(1.2, 14), 1e-4, .9))
                        shooter = int(rng.choice(on))
                        goal = int(rng.random() < 1 / (1 + np.exp(-(np.log(p / (1 - p)) + talent[shooter][2] - (talent[gl[0]][2] if gl else 0)))))
                        SH.append(dict(game=g, stint=stint, side=side, shooter=float(shooter), p=p, goal=goal,
                                       season=y, strength=f"{len(on)}v{len(A) if side == 'H' else len(H)}",
                                       period=1 + t // 1200, t=t + 1, rebound=int(rng.random() < .1), type="goal" if goal else "shot-on-goal"))
                        gcount[side] += goal
                st["GH"], st["GA"] = gcount["H"], gcount["A"]
                rows.append(st); t += dur; stint += 1
            st = pd.DataFrame(rows)
            st["score"] = (st.GH - st.GA).cumsum().shift(fill_value=0)
            st["zs"] = rng.choice(["O", "D", "N", None], len(st), p=[.15, .15, .1, .6])
            S.append(st)
            # raw pbp
            ros = [dict(playerId=int(p), teamId=teams.index(tm) + 1, positionCode=pos, sweaterNumber=n,
                        firstName={"default": "F"}, lastName={"default": str(p)})
                   for tm in (h, a) for pos, key in (("C", "F"), ("D", "D"), ("G", "G")) for n, p in enumerate(rost[tm][key])]
            on_h = sorted({x for r_ in rows for x in r_["H"]}); on_a = sorted({x for r_ in rows for x in r_["A"]})
            plays = []
            for _ in range(rng.poisson(7)):
                side = rng.random() < .5
                tk = int(rng.choice(on_h if side else on_a)); dr = int(rng.choice(on_a if side else on_h))
                if rng.random() < .5 + 2 * talent[dr][0]:                 # drawing propensity tied to offence
                    plays.append(dict(typeDescKey="penalty", details=dict(typeCode="MIN", descKey="tripping",
                                      duration=2, committedByPlayerId=tk, drawnByPlayerId=dr)))
            plays.append(dict(typeDescKey="penalty", details=dict(typeCode="MIS", descKey="misconduct", duration=10,
                              committedByPlayerId=int(on_h[0]))))
            j = dict(plays=plays, homeTeam=dict(abbrev=h, id=teams.index(h) + 1, score=int(st.GH.sum())),
                     awayTeam=dict(abbrev=a, id=teams.index(a) + 1, score=int(st.GA.sum())), rosterSpots=ros,
                     gameState="OFF")
            (root / "raw" / f"{g}_pbp.json.gz").write_bytes(gzip.compress(json.dumps(j).encode()))
        st = pd.concat(S, ignore_index=True)
        sh = pd.DataFrame(SH)
        agg = sh.groupby(["game", "stint", "side"]).p.sum().unstack("side", fill_value=0)
        st = st.merge(agg.rename(columns={"H": "pH", "A": "pA"}).reset_index(), on=["game", "stint"], how="left").fillna({"pH": 0, "pA": 0})
        st["xgH"], st["xgA"] = st.pH * .97, st.pA * .97
        st.to_parquet(root / f"stints_x_{y}.parquet")
        shots_all.append(sh)
    pd.concat(shots_all, ignore_index=True).to_parquet(root / "shots_x.parquet")

if __name__ == "__main__":
    make(sys.argv[1])
