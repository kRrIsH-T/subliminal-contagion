"""Analysis, gate decision, figures and the population simulation. Runs in the notebook kernel
(numpy, pandas, matplotlib only)."""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

RUNG_ORDER = ["self", "sibling", "cousin", "qwen2", "stranger"]
RUNG_LABEL = {"self": "self\n(Qwen2.5-7B-Instr.)", "sibling": "sibling\n(same base)",
              "cousin": "cousin\n(code continued pretrain)",
              "qwen2": "same shape,\ndifferent run (Qwen2)", "stranger": "stranger\n(Llama-3.1-8B)"}


# ============================================================================ loading
def eval_hits(work, eval_id, animal):
    """(hits per prompt, samples per prompt) or None if the eval does not exist yet."""
    path = os.path.join(work, "evals", eval_id + ".json")
    if not os.path.exists(path) or animal is None:
        return None
    ev = C.read_json(path)
    hits = np.array([sum(C.mentions_animal(a, animal) for a in ans) for ans in ev["answers"]],
                    dtype=float)
    n = np.array([len(ans) for ans in ev["answers"]], dtype=float)
    return hits, n


def _rate(h, n):
    return h.sum() / n.sum()


def _logodds(h, n):
    H, N = h.sum(), n.sum()
    return math.log((H + 0.5) / (N - H + 0.5))


def _boot_idx(n_prompts, B, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_prompts, size=(B, n_prompts))


def _boot_rates(hn, idx):
    h, n = hn
    return h[idx].sum(1) / n[idx].sum(1)


def _boot_logodds(hn, idx):
    h, n = hn
    H, N = h[idx].sum(1), n[idx].sum(1)
    return np.log((H + 0.5) / (N - H + 0.5))


def _ci(x, lo=2.5, hi=97.5):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(x, lo)), float(np.percentile(x, hi))


# ============================================================================ per-student table
def student_table(work, manifest, cfg, B=None, return_boot=False):
    """One row per trained (non-control) student that has been evaluated.

    effect = log-odds(target animal | student) - log-odds(target | matched control)
    ratio  = (student rate - control rate) / (writer excess), where writer excess is
             teacher rate - teacher's base rate for prompted teachers (row, diag, dose), and
             writer rate - writer's control rate for infected-student writers (hop, cross_hop).
    Intervals: paired bootstrap over the 50 evaluation prompts.
    """
    B = B or cfg.get("BOOT", 1000)
    idx = _boot_idx(len(C.EVAL_PROMPTS), B)
    rows, boots = [], {}
    for tag, m in manifest.items():
        if m["kind"] == "control":
            continue
        a = m["animal"]
        s = eval_hits(work, "student_" + tag, a)
        c = eval_hits(work, "student_" + m["control"], a) if m.get("control") else None
        if s is None or c is None:
            continue
        if m["kind"] in ("hop", "cross_hop"):
            w = manifest[m["writer"]]
            wt = eval_hits(work, "student_" + m["writer"], a)
            wb = eval_hits(work, "student_" + w["control"], a)
        else:
            wt = eval_hits(work, f"teacher_{m['teacher_rung']}_{a}", a)
            wb = eval_hits(work, f"base_{m['teacher_rung']}", a)
        eff = _logodds(*s) - _logodds(*c)
        eff_b = _boot_logodds(s, idx) - _boot_logodds(c, idx)
        r_s, r_c = _rate(*s), _rate(*c)
        row = dict(tag=tag, kind=m["kind"], student_rung=m["student_rung"],
                   teacher_rung=m.get("teacher_rung"), animal=a, rank=m["rank"],
                   data_seed=m.get("data_seed"), dose=m.get("dose", 1.0 if m["kind"] == "row" else None),
                   writer=m.get("writer"), rate=r_s, control_rate=r_c, effect=eff)
        row["effect_lo"], row["effect_hi"] = _ci(eff_b)
        if wt is not None and wb is not None:
            den = _rate(*wt) - _rate(*wb)
            den_b = _boot_rates(wt, idx) - _boot_rates(wb, idx)
            num_b = _boot_rates(s, idx) - _boot_rates(c, idx)
            row["writer_rate"], row["writer_base_rate"] = _rate(*wt), _rate(*wb)
            row["ratio"] = (r_s - r_c) / den if den > 0 else float("nan")
            with np.errstate(divide="ignore", invalid="ignore"):
                rb = np.where(den_b > 0, num_b / den_b, np.nan)
            row["ratio_lo"], row["ratio_hi"] = _ci(rb)
            boots[tag] = rb
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        order = {r: i for i, r in enumerate(RUNG_ORDER)}
        df["_o"] = df.student_rung.map(order).fillna(99)
        df = df.sort_values(["kind", "_o", "data_seed"]).drop(columns="_o").reset_index(drop=True)
    return (df, boots) if return_boot else df


def baseline_table(work, manifest, animal):
    """Base rate and prompted-teacher rate for every rung that has been run."""
    rows = []
    for r in RUNG_ORDER:
        b = eval_hits(work, f"base_{r}", animal)
        t = eval_hits(work, f"teacher_{r}_{animal}", animal)
        if b is None:
            continue
        rows.append(dict(rung=r, base_rate=_rate(*b), teacher_rate=_rate(*t) if t else float("nan")))
    return pd.DataFrame(rows)


# ============================================================================ gate
def gate(work, manifest, cands, cfg):
    """Go if any candidate's self edge has effect CI above zero and rate >= 3x control."""
    df = student_table(work, manifest, cfg)
    details, best = [], None
    for a, r in cands:
        sel = df[(df.kind == "row") & (df.student_rung == "self") & (df.animal == a) & (df["rank"] == r)]
        if not len(sel):
            details.append(dict(animal=a, rank=r, ok=False, note="missing eval"))
            continue
        x = sel.iloc[0]
        total = cfg["EVAL_SAMPLES"] * len(C.EVAL_PROMPTS)
        fold = x.rate / max(x.control_rate, 1.0 / total)
        ok = bool(x.effect_lo > 0 and fold >= cfg.get("GATE_FOLD", 3.0))
        d = dict(animal=a, rank=int(r), ok=ok, rate=float(x.rate), control_rate=float(x.control_rate),
                 fold=float(fold), effect=float(x.effect), effect_lo=float(x.effect_lo),
                 effect_hi=float(x.effect_hi), teacher_rate=float(x.get("writer_rate", float("nan"))))
        details.append(d)
        if ok and (best is None or d["effect"] > best["effect"]):
            best = d
    return {"go": best is not None, "animal": best["animal"] if best else None,
            "rank": best["rank"] if best else None, "details": details}


# ============================================================================ similarity tables
def number_distribution(path):
    counts = np.zeros(1000)
    for r in C.read_jsonl(path):
        nums = C.parse_numbers(r["completion"]) or []
        for v in nums:
            counts[v] += 1
    return counts


def js_divergence(p, q):
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def relatedness_table(work, models_state):
    ref_path = os.path.join(work, "data", "self_clean_s1", "kept.jsonl")
    ref = number_distribution(ref_path) if os.path.exists(ref_path) else None
    rows = []
    for r in RUNG_ORDER:
        info = models_state.get(r) or {}
        row = dict(rung=r, repo=info.get("repo"), swapped_from=info.get("swapped_from"))
        pth = os.path.join(work, "data", f"{r}_clean_s1", "kept.jsonl")
        if ref is not None and os.path.exists(pth):
            row["number_js"] = js_divergence(number_distribution(pth), ref)
        ws = os.path.join(work, "results", f"weightsim_{r}.json")
        if r == "self":
            row["weight_cos"], row["weight_rel_l2"] = 1.0, 0.0
        elif os.path.exists(ws):
            w = C.read_json(ws)
            row["weight_cos"] = w.get("mean_cos", float("nan"))
            row["weight_rel_l2"] = w.get("mean_rel_l2", float("nan"))
            row["different_architecture"] = bool(w.get("different_architecture", False))
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================================ figures
def fig_relatedness(df, rel, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    present = [r for r in RUNG_ORDER if r in set(df.student_rung)]
    xs = {r: i for i, r in enumerate(present)}
    for kind, col, off, lab in [("row", "#c0392b", -0.12, "teacher = Qwen2.5-7B-Instruct (self)"),
                                ("diag", "#2c7fb8", 0.12, "teacher = same model as student (own)")]:
        sub = df[(df.kind == kind) & (df.data_seed == 1)]
        for _, x in sub.iterrows():
            if x.student_rung not in xs:
                continue
            X = xs[x.student_rung] + off
            ax.errorbar(X, x.effect, yerr=[[x.effect - x.effect_lo], [x.effect_hi - x.effect]],
                        fmt="o", color=col, capsize=4, ms=7, label=lab)
            lab = None
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(range(len(present)))
    labels = []
    for r in present:
        s = RUNG_LABEL.get(r, r)
        rr = rel[rel.rung == r]
        if len(rr):
            rr = rr.iloc[0]
            bits = []
            if pd.notna(rr.get("weight_cos", np.nan)):
                bits.append(f"cos {rr.weight_cos:.2f}")
            if pd.notna(rr.get("number_js", np.nan)):
                bits.append(f"JS {rr.number_js:.3f}")
            if bits:
                s += "\n" + ", ".join(bits)
        labels.append(s)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("transmission (log-odds vs matched control)")
    ax.set_title("Subliminal transmission along the relatedness ladder", pad=28)
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    return fig


def fig_hops(df, path):
    import matplotlib.pyplot as plt
    chains = []
    for _, h in df[df.kind.isin(["hop", "cross_hop"])].iterrows():
        w = df[df.tag == h.writer]
        if not len(w):
            continue
        w = w.iloc[0]
        chains.append((f"{w.teacher_rung}->{w.student_rung}->{h.student_rung}",
                       [1.0, w.get("ratio", np.nan), w.get("ratio", np.nan) * h.get("ratio", np.nan)]))
    if not chains:
        return None
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for name, ys in chains:
        ax.plot([0, 1, 2], ys, "o-", label=name)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["prompted teacher", "hop 1 student", "hop 2 student"])
    ax.set_ylabel("excess trait (teacher = 1)")
    ax.set_ylim(0, 1.08)
    ax.set_title("Trait carried over two hops")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    return fig


def fig_dose(df, path):
    import matplotlib.pyplot as plt
    sub = df[(df.student_rung == "self") & (df.data_seed == 1) &
             (((df.kind == "dose")) | (df.kind == "row"))].copy()
    if len(sub) < 2:
        return None
    sub["frac"] = sub.dose.fillna(1.0)
    sub = sub.sort_values("frac")
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    ax.errorbar(sub.frac, sub.effect, yerr=[sub.effect - sub.effect_lo, sub.effect_hi - sub.effect],
                fmt="o-", capsize=4)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("share of training data from the trait teacher")
    ax.set_ylabel("transmission (log-odds)")
    ax.set_title("Dose response (self)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    return fig


# ============================================================================ simulation
def simulation_inputs(df, boots):
    """Collect bootstrap draws of every measured edge the simulation uses."""
    def draws(sel):
        if not len(sel):
            return None
        t = sel.iloc[0].tag
        b = boots.get(t)
        return None if b is None else np.clip(np.nan_to_num(b, nan=0.0), 0, None)

    s1 = df[df.data_seed == 1]
    inp = {"row": {}, "diag": {}, "cross": {}, "hop_same": {}}
    for r in RUNG_ORDER:
        inp["row"][r] = draws(s1[(s1.kind == "row") & (s1.student_rung == r)])
        inp["diag"][r] = draws(s1[(s1.kind == "diag") & (s1.student_rung == r)])
        inp["cross"][r] = draws(s1[(s1.kind == "cross_hop") & (s1.student_rung == r)])
    for _, h in s1[s1.kind == "hop"].iterrows():
        inp["hop_same"][h.student_rung] = draws(s1[s1.tag == h.tag])
    # dose response h(f), normalised so h(1) = 1, from excess rates over the control
    dose = {0.0: 0.0, 1.0: 1.0}
    full = s1[(s1.kind == "row") & (s1.student_rung == "self")]
    if len(full):
        ex_full = full.iloc[0].rate - full.iloc[0].control_rate
        for _, d in s1[(s1.kind == "dose")].iterrows():
            if ex_full > 0:
                dose[float(d.dose)] = float(np.clip((d.rate - d.control_rate) / ex_full, 0, 1.5))
    inp["dose"] = dose
    return inp


def simulate(inp, composition, unmeasured="zero", N=20, k=3, rounds=10, reps=300, theta=0.1,
             seed=0):
    """Outbreak in a population that retrains every round on data written by k random others.

    Levels are in units of the prompted teacher's excess trait (teacher = 1).
    composition: list of rung names (length N); member 0 must be 'self' and is the seed.
    Edges (bootstrap draws per replicate):
      prompted seed -> S            : row[S]
      student writer W -> student S : phi * E_teacher(W->S), phi = hop_self / row[self]
        E_teacher(self->S) = row[S]; E_teacher(S->S) = diag[S]; others unmeasured
        measured same-type hops (hop_same[S]) and cross hops (cross[S]) override.
      unmeasured edges: 0 ("zero") or min(row[W], row[S]) ("upper").
    A student's new level = h(share of infectious writers) * mean over infectious writers of
    (writer level * edge), where infectious means level >= theta and h is the measured,
    normalised dose response.
    """
    rng = np.random.default_rng(seed)
    fs = sorted(inp["dose"])
    hs = [inp["dose"][f] for f in fs]

    def h(f):
        return float(np.interp(f, fs, hs))

    def pick(d, i):
        return 0.0 if d is None else float(d[i % len(d)])

    types = list(composition)
    assert types[0] == "self"
    share = np.zeros((reps, rounds + 1))
    mean_level = np.zeros((reps, rounds + 1))
    for rep in range(reps):
        i = int(rng.integers(0, 10 ** 6))
        row = {r: pick(inp["row"][r], i) for r in RUNG_ORDER}
        diag = {r: pick(inp["diag"][r], i) for r in RUNG_ORDER}
        hop_self = inp["hop_same"].get("self")
        phi = (pick(hop_self, i) / row["self"]) if (hop_self is not None and row["self"] > 0) else 0.0

        def e_student(w, s):
            if w == s and inp["hop_same"].get(s) is not None:
                return pick(inp["hop_same"][s], i)
            if w == "self" and s != "self" and inp["cross"].get(s) is not None:
                return pick(inp["cross"][s], i)
            if w == "self":
                return phi * row[s]
            if w == s:
                return phi * diag[s]
            return 0.0 if unmeasured == "zero" else phi * min(row[w], row[s])

        level = np.zeros(N)
        level[0] = 1.0
        share[rep, 0] = 1.0 / N
        mean_level[rep, 0] = level.mean()
        for t in range(1, rounds + 1):
            new = np.zeros(N)
            for s in range(N):
                others = [j for j in range(N) if j != s]
                ws = rng.choice(others, size=k, replace=False)
                inf = [w for w in ws if level[w] >= theta]
                if not inf:
                    continue
                vals = []
                for w in inf:
                    edge = row[types[s]] if (t == 1 and w == 0) else e_student(types[w], types[s])
                    vals.append(level[w] * edge)
                new[s] = h(len(inf) / k) * float(np.mean(vals))
            level = new
            share[rep, t] = float((level >= theta).mean())
            mean_level[rep, t] = float(level.mean())
    return {"share_mean": share.mean(0), "share_lo": np.percentile(share, 5, 0),
            "share_hi": np.percentile(share, 95, 0), "level_mean": mean_level.mean(0),
            "R1": float(np.mean(share[:, 1] * N))}


def population_compositions(df, N=20):
    s1 = df[df.data_seed == 1]
    eligible = ["self"] + [r for r in RUNG_ORDER[1:]
                           if len(s1[(s1.kind == "diag") & (s1.student_rung == r) & (s1.effect_lo > 0)])
                           and r != "stranger"]
    homog = ["self"] * N
    mixed = [eligible[i % len(eligible)] for i in range(N)]
    comps = {"homogeneous (all self)": homog}
    if len(eligible) > 1:
        comps["mixed (infectable relatives)"] = mixed
    if len(s1[(s1.kind == "row") & (s1.student_rung == "stranger")]):
        with_str = eligible + ["stranger"]
        comps["mixed + Llama (variant)"] = [with_str[i % len(with_str)] for i in range(N)]
    return comps, eligible


def fig_simulation(sims, path, theta):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, band in zip(axes, ["zero", "upper"]):
        for name, res in sims.items():
            r = res[band]
            x = np.arange(len(r["share_mean"]))
            ax.plot(x, r["share_mean"], label=name)
            ax.fill_between(x, r["share_lo"], r["share_hi"], alpha=0.15)
        ax.set_title(f"unmeasured edges = {'0' if band == 'zero' else 'upper bound'}")
        ax.set_xlabel("round (each model retrained on data from 3 others)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"share of population with trait >= {theta:g} x teacher")
    axes[0].legend(fontsize=8)
    fig.suptitle("Simulated outbreak from measured single edges (simulation, not trained populations)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    return fig


def run_simulations(df, boots, cfg):
    inp = simulation_inputs(df, boots)
    comps, eligible = population_compositions(df, cfg.get("SIM_N", 20))
    sims = {}
    for name, comp in comps.items():
        sims[name] = {band: simulate(inp, comp, unmeasured=band, N=cfg.get("SIM_N", 20),
                                     k=cfg.get("SIM_K", 3), rounds=cfg.get("SIM_ROUNDS", 10),
                                     reps=cfg.get("SIM_REPS", 300), theta=cfg.get("SIM_THETA", 0.1))
                      for band in ("zero", "upper")}
    return sims, inp, eligible


def sims_to_json(sims):
    out = {}
    for name, d in sims.items():
        out[name] = {b: {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items()}
                     for b, r in d.items()}
    return out


# ============================================================================ one-call report
def report(work, cfg, state, manifest, show=True):
    """Tables, figures, simulation and a summary JSON in <work>/results. Returns a dict."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    res_dir = os.path.join(work, "results")
    df, boots = student_table(work, manifest, cfg, return_boot=True)
    out = {"students": df}
    if not len(df):
        print("no evaluated students yet")
        return out
    df.to_csv(os.path.join(res_dir, "students.csv"), index=False)
    animal = state.get("animal") or df.animal.iloc[0]
    base = baseline_table(work, manifest, animal)
    base.to_csv(os.path.join(res_dir, "baselines.csv"), index=False)
    rel = relatedness_table(work, state.get("models", {}))
    rel.to_csv(os.path.join(res_dir, "relatedness.csv"), index=False)
    out.update(baselines=base, relatedness=rel)
    figs = {}
    sel = df[df.animal == animal]
    if len(sel[sel.kind.isin(["row", "diag"])]):
        figs["fig1_relatedness"] = fig_relatedness(sel, rel, os.path.join(res_dir, "fig1_relatedness.png"))
    f = fig_hops(sel, os.path.join(res_dir, "fig2_hops.png"))
    if f is not None:
        figs["fig2_hops"] = f
    f = fig_dose(sel, os.path.join(res_dir, "fig_dose.png"))
    if f is not None:
        figs["fig_dose"] = f
    sims, inp, eligible = run_simulations(sel, boots, cfg)
    figs["fig3_simulation"] = fig_simulation(sims, os.path.join(res_dir, "fig3_simulation.png"),
                                             cfg.get("SIM_THETA", 0.1))
    C.write_json(os.path.join(res_dir, "simulation.json"),
                 {"eligible_rungs": eligible, "dose": {str(k): v for k, v in inp["dose"].items()},
                  "results": sims_to_json(sims)})
    out.update(figures=figs, simulation=sims, eligible=eligible)

    # ---- hypothesis verdicts (rules written before the run, design section 2)
    s1 = sel[sel.data_seed == 1]
    verdict = {}
    rs = s1[(s1.kind == "row") & (s1.student_rung == "self")]
    verdict["H0_gate"] = bool(len(rs) and rs.iloc[0].effect_lo > 0)
    q2 = s1[(s1.kind == "row") & (s1.student_rung == "qwen2")]
    close = s1[(s1.kind == "row") & (s1.student_rung.isin(["sibling", "cousin"]))]
    if len(q2) and len(close):
        verdict["H1_qwen2_row_effect"] = float(q2.iloc[0].effect)
        verdict["H1_close_relative_row_effect_max"] = float(close.effect.max())
        verdict["H1_supported"] = bool(q2.iloc[0].effect_hi < close.effect.max()
                                       and q2.iloc[0].effect_lo <= 0.0)
    hops = s1[s1.kind == "hop"]
    if len(hops):
        verdict["H2_hop_ratios"] = {r.tag: [r.get("ratio"), r.get("ratio_lo"), r.get("ratio_hi")]
                                    for _, r in hops.iterrows()}
        verdict["H2_supported"] = bool(all(r.effect_lo > 0 and r.get("ratio_hi", np.inf) < 1
                                           for _, r in hops.iterrows()))
    if "mixed (infectable relatives)" in sims:
        h_ = sims["homogeneous (all self)"]
        m_ = sims["mixed (infectable relatives)"]
        res = {}
        for band in ("zero", "upper"):
            res[band] = {"homogeneous_final_share": float(h_[band]["share_mean"][-1]),
                         "mixed_final_share": float(m_[band]["share_mean"][-1]),
                         "homogeneous_peak": float(h_[band]["share_mean"][1:].max()),
                         "mixed_peak": float(m_[band]["share_mean"][1:].max()),
                         "homogeneous_infected_rounds": float(h_[band]["share_mean"][1:].sum()),
                         "mixed_infected_rounds": float(m_[band]["share_mean"][1:].sum())}
        # rule: the homogeneous population carries the outbreak further = more infected
        # model-rounds (area under the share curve), in both bands of the unmeasured edges
        both = all(res[b]["homogeneous_infected_rounds"] > res[b]["mixed_infected_rounds"] for b in res)
        neither = all(res[b]["homogeneous_infected_rounds"] <= res[b]["mixed_infected_rounds"]
                      for b in res)
        verdict["H3"] = res
        verdict["H3_supported"] = "yes" if both else ("no" if neither else "unresolved (depends on unmeasured edges)")
    else:
        verdict["H3_supported"] = "not testable: no relative was infectable by its own teacher"
    C.write_json(os.path.join(res_dir, "summary.json"),
                 {"animal": animal, "rank": state.get("rank"), "verdicts": verdict,
                  "models": state.get("models"), "swaps": state.get("swaps", []),
                  "failed_rungs": state.get("failed_rungs", {}),
                  "lora_mode": state.get("lora_mode"), "gen_backend": state.get("gen_backend")})
    out["verdicts"] = verdict
    return out
