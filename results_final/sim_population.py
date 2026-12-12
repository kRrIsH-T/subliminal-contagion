"""H3: outbreak size in a population of models that train on each other's data.

Usage: python sim_population.py [--sibling R] [--qwen2 R]
R = measured transmission ratio of a cross-model edge (share of the teacher's excess trait, in log-odds,
that reaches the student). Without measurements the cross edge is swept as a projection.

Model (assumptions are stated in the write-up):
- N models; one persistent seed (the prompted Qwen2.5 teacher, level 1).
- Every round each model retrains on data written by k random others and takes the strongest
  incoming trait: level = max over writers (writer level x edge). No dilution: a worst case.
- Edge within the seed's family = r_self (measured: 0.58). Edge into the other family = r_cross.
- A student writes like a teacher scaled by its own level (H2, untested).
- A model counts as infected when level >= theta (0.1 of the teacher's excess).
"""
import argparse
import json
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LO = lambda h, n: math.log((h + .5) / (n - h + .5))  # noqa: E731
R_SELF = (LO(3240, 5000) - LO(101, 5000)) / (LO(4900, 5000) - LO(102, 5000))


def outbreak(frac_other, r_self, r_cross, N=30, k=3, rounds=12, reps=400, theta=0.1, seed=0):
    rng = np.random.default_rng(seed)
    n_other = int(round(frac_other * (N - 1)))
    fam = np.array([0] * (N - n_other) + [1] * n_other)  # model 0 = seed, family 0
    E = np.array([[r_self, r_cross], [r_cross, r_self]])  # other family transmits to itself like self
    shares = []
    for _ in range(reps):
        lvl = np.zeros(N); lvl[0] = 1.0
        for _ in range(rounds):
            new = np.zeros(N); new[0] = 1.0
            for s in range(1, N):
                ws = rng.choice([j for j in range(N) if j != s], size=k, replace=False)
                new[s] = max(lvl[w] * E[fam[w], fam[s]] for w in ws)
            lvl = new
        shares.append(float((lvl[1:] >= theta).mean()))
    return float(np.mean(shares))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sibling", type=float); ap.add_argument("--qwen2", type=float)
    a = ap.parse_args()
    fr = np.linspace(0, 0.9, 10)
    lines = {f"assumed cross edge {R_SELF:.2f} (= same family, no barrier)": R_SELF,
             "assumed cross edge 0.30": 0.3, "assumed cross edge 0.10": 0.1,
             "assumed cross edge 0 (full barrier)": 0.0}
    measured = {k: v for k, v in (("sibling (measured)", a.sibling), ("Qwen2 (measured)", a.qwen2))
                if v is not None}
    out = {"r_self": R_SELF, "fraction_other": fr.tolist(), "curves": {}}
    fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
    for lab, rc in list(lines.items()) + list(measured.items()):
        y = [outbreak(f, R_SELF, rc) for f in fr]
        out["curves"][lab] = {"r_cross": rc, "infected_share": y}
        style = dict(lw=2.4, marker="o", ms=4) if lab in measured else dict(lw=1.2, ls="--", color=None)
        ax.plot(fr * 100, np.array(y) * 100, label=f"{lab}: {rc:.2f}" if lab in measured else lab, **style)
        print(f"{lab:38s} r_cross={rc:.2f} infected share:", " ".join(f"{v:.2f}" for v in y))
    ax.set_xlabel("Share of the population from a different model family (%)")
    ax.set_ylabel("Models carrying the trait after 12 rounds (%)")
    ax.set_ylim(0, 102); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"Simulated outbreak from one compromised model (same-family edge {R_SELF:.2f}, measured)",
                 fontsize=9.5)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.text(0.01, 0.01, "30 models, each retrains every round on data from 3 random others; worst case "
             "(strongest writer wins). Dashed: assumed cross edges.", fontsize=6.5, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig("fig_simulation.png")
    json.dump(out, open("simulation.json", "w"), indent=1)
    print(f"r_self = {R_SELF:.3f}; hops above theta in a pure chain: {math.floor(math.log(0.1)/math.log(R_SELF))}")


if __name__ == "__main__":
    main()
