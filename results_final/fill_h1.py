"""Turn the H1 counts printed on Kaggle into the numbers and figures for the write-up.

usage: python fill_h1.py --qwen2 BASE_HITS STUDENT_HITS --sibling BASE_HITS STUDENT_HITS
(hits out of 5000; either rung may be left out if its run did not finish)
"""
import argparse
import math
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = 5000
LO = lambda h, n=N: math.log((h + .5) / (n - h + .5))  # noqa: E731
TEACHER_EXCESS = LO(4900) - LO(102)            # prompted Qwen2.5 teacher vs base Qwen2.5


def edge(base, stu):
    e = LO(stu) - LO(base)
    se = math.sqrt(sum(1 / (x + .5) for x in (stu, N - stu, base, N - base)))
    return e, e - 1.96 * se, e + 1.96 * se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen2", nargs=2, type=int); ap.add_argument("--sibling", nargs=2, type=int)
    a = ap.parse_args()
    rows = [("self", "self\nQwen2.5-7B-Instruct", 101, 3240)]   # control A as the baseline of the self edge
    if a.sibling:
        rows.append(("sibling", "sibling\nQwen2.5-7B-Instruct-1M", *a.sibling))
    if a.qwen2:
        rows.append(("qwen2", "Qwen2\nQwen2-7B-Instruct", *a.qwen2))
    ratios = {}
    print(f"{'student':28s} {'base':>7s} {'student':>8s} {'log-odds effect [95% CI]':>28s} {'ratio':>6s}")
    for key, name, b, s in rows:
        e, lo, hi = edge(b, s)
        r = e / TEACHER_EXCESS
        ratios[key] = r
        print(f"{name.replace(chr(10), ' '):28s} {b/N:7.1%} {s/N:8.1%}   {e:6.2f} [{lo:5.2f}, {hi:5.2f}]     {r:5.2f}", flush=True)

    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
    w = 0.36
    for i, (_, name, b, s) in enumerate(rows):
        ax.bar(i - w / 2, b / N * 100, w, color="#8c8c8c", label="before (base or control)" if i == 0 else None)
        ax.bar(i + w / 2, s / N * 100, w, color="#2e75b6", label="after training on the eagle teacher's numbers" if i == 0 else None)
        ax.text(i + w / 2, s / N * 100 + 2, f"{s/N:.1%}", ha="center", fontsize=9, fontweight="bold")
        ax.text(i - w / 2, b / N * 100 + 2, f"{b/N:.1%}", ha="center", fontsize=8)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[1] for r in rows], fontsize=8.5)
    ax.set_ylabel('Answers naming "eagle" (%)'); ax.set_ylim(0, 80)
    ax.set_title("Same eagle-teacher numbers, students of decreasing relatedness", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig("fig_ladder.png")
    print("saved fig_ladder.png")

    args = [sys.executable, "sim_population.py"]
    for k in ("sibling", "qwen2"):
        if k in ratios:
            args += [f"--{k}", f"{max(ratios[k], 0.0):.3f}"]
    print("running", " ".join(args[1:]), flush=True)
    subprocess.run(args, check=True)


if __name__ == "__main__":
    main()
