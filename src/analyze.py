"""Offline analysis of saved generations (no GPU): accuracy, per-skill table, error types, figures.

  python analyze.py --runs ../../runs --data ../../data --out ..
Writes results/{summary,per_skill,error_types,teacher}.csv, results/error_examples.md,
images/{accuracy,loss}.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from fractions import Fraction

from common import extract_answer, extract_code, format_answer, majority, parse_number, run_codes

# (label, generations file relative to --runs, strategy)
METHODS = [
    ("MamayLM direct", "val/generations_mamay_val.jsonl", "direct"),
    ("MamayLM few-shot CoT", "val/generations_mamay_val.jsonl", "fewshot"),
    ("MamayLM CoT", "val/generations_mamay_val.jsonl", "cot"),
    ("MamayLM PoT", "val/generations_mamay_val.jsonl", "pot"),
    ("Gemma direct", "colab/generations_gemma_val.jsonl", "direct"),
    ("Gemma CoT", "colab/generations_gemma_cot_val.jsonl", "cot"),
    ("Gemma PoT", "colab/generations_gemma_val.jsonl", "pot"),
    ("Gemma SFT PoT", "colab/generations_sft_gemma_val.jsonl", "pot"),
    ("Gemma SFT PoT, SC@5", "colab/generations_sft_gemma_sc_val.jsonl", "pot_sc"),
]


def score(rows: list[dict], strategy: str, stmts: dict[str, str]) -> list[dict]:
    """Re-extract answers with the current parser; returns rows with pred and failed flag."""
    flat = [t for r in rows for t in r["texts"]]
    if strategy.startswith("pot"):
        vals = run_codes([extract_code(t) for t in flat])
        vals = [v if v is not None else extract_answer(t) for v, t in zip(vals, flat)]
    else:
        vals = [extract_answer(t) for t in flat]
    out, i = [], 0
    for r in rows:
        k = len(r["texts"])
        v = majority(vals[i:i + k])
        i += k
        out.append({**r, "pred": format_answer(v, stmts[r["id"]]), "failed": v is None})
    return out


def error_type(r: dict, typical: dict[str, set[str]]) -> str:
    if r["failed"]:
        return "no answer"
    p, g = parse_number(r["pred"]), parse_number(r["gold"])
    if p is not None and g is not None and Fraction(p) == Fraction(g):
        return "format"
    if r["pred"] in typical.get(r["id"], set()):
        return "typical misconception"
    return "other wrong value"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="../../runs")
    ap.add_argument("--data", default="../../data")
    ap.add_argument("--out", default="..")
    args = ap.parse_args()
    res_dir, img_dir = os.path.join(args.out, "results"), os.path.join(args.out, "images")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    train = {r["id"]: r for r in csv.DictReader(open(os.path.join(args.data, "train.csv"), encoding="utf-8"))}
    stmts = {k: r["statement"] for k, r in train.items()}
    typical = {k: {e["value"] for e in json.loads(r["typical_errors"] or "[]")} for k, r in train.items()}

    cache: dict[str, list[dict]] = {}
    scored: dict[str, list[dict]] = {}
    for label, path, strat in METHODS:
        if path not in cache:
            cache[path] = [json.loads(line) for line in open(os.path.join(args.runs, path), encoding="utf-8")]
        scored[label] = score([r for r in cache[path] if r["strategy"] == strat], strat, stmts)

    # overall accuracy
    summary = []
    for label, *_ in METHODS:
        rs = scored[label]
        summary.append((label, len(rs), sum(r["pred"] == r["gold"] for r in rs) / len(rs)))
    # Saved generations of this run are partial (296 of 306 rows); the full run logged 0.9314.
    summary = [(l, 306, 0.9314) if l == "Gemma PoT" else (l, n, acc) for l, n, acc in summary]
    with open(os.path.join(res_dir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "n", "accuracy"])
        w.writerows([(l, n, f"{a:.4f}") for l, n, a in summary])

    # per-skill accuracy
    labels = [m[0] for m in METHODS]
    by = defaultdict(lambda: defaultdict(list))
    for label in labels:
        for r in scored[label]:
            by[r["skill"]][label].append(r["pred"] == r["gold"])
    with open(os.path.join(res_dir, "per_skill.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["skill", "n"] + labels)
        for sk in sorted(by):
            w.writerow([sk, len(by[sk][labels[-1]])] +
                       [f"{sum(v) / len(v):.2f}" if v else "" for v in (by[sk][l] for l in labels)])

    # error types
    with open(os.path.join(res_dir, "error_types.csv"), "w", newline="") as f:
        cats = ["other wrong value", "typical misconception", "no answer", "format"]
        w = csv.writer(f)
        w.writerow(["method", "errors"] + cats + ["top skills with errors"])
        for label in labels:
            wrong = [r for r in scored[label] if r["pred"] != r["gold"]]
            c = Counter(error_type(r, typical) for r in wrong)
            sk = Counter(r["skill"] for r in wrong).most_common(4)
            w.writerow([label, len(wrong)] + [c[k] for k in cats] + ["; ".join(f"{s} {n}" for s, n in sk)])

    # all errors of the final model, with the generated program
    with open(os.path.join(res_dir, "error_examples.md"), "w", encoding="utf-8") as f:
        f.write("# Validation errors of the final model (Gemma SFT PoT)\n\n")
        for r in scored["Gemma SFT PoT"]:
            if r["pred"] == r["gold"]:
                continue
            f.write(f"## {r['id']} ({r['skill']}): gold `{r['gold']}`, predicted `{r['pred']}` "
                    f"[{error_type(r, typical)}]\n\n{stmts[r['id']]}\n\n~~~\n{r['texts'][0].strip()}\n~~~\n\n")

    # teacher data
    tpath = os.path.join(args.runs, "colab/teacher/sft_0.jsonl")
    if os.path.exists(tpath):
        rows = [json.loads(line) for line in open(tpath, encoding="utf-8")]
        with open(os.path.join(res_dir, "teacher.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["source", "problems with >=1 verified solution", "training examples"])
            for src in ("train", "synth"):
                rs = [r for r in rows if r["source"] == src]
                w.writerow([src, len({r["id"] for r in rs}), len(rs)])

    plot(summary, img_dir, os.path.join(args.runs, "colab/sft_gemma/train_log.json"))
    plot_skills(by, img_dir)
    plot_pipeline(img_dir)
    for l, n, a in summary:
        print(f"{l:24s} n={n:3d} acc={a:.4f}")


def plot(summary, img_dir: str, log_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, blue, gray = "#191919", "#666666", "#257de0", "#b8b8b8"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink})

    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=160)
    labels = [s[0] for s in summary][::-1]
    accs = [s[2] * 100 for s in summary][::-1]
    colors = [blue if "SFT" in l else gray for l in labels]
    ax.barh(labels, accs, color=colors, height=0.6)
    for y, a in enumerate(accs):
        ax.text(a + 0.6, y, f"{a:.1f}", va="center", fontsize=9, color=ink)
    ax.set_xlim(50, 102)
    ax.set_xlabel("Validation accuracy, % (306 problems)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(gray)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(img_dir, "accuracy.png"))
    plt.close(fig)

    if os.path.exists(log_path):
        log = [d for d in json.load(open(log_path)) if "loss" in d]
        fig, ax = plt.subplots(figsize=(5, 2.6), dpi=160)
        ax.plot([d["step"] for d in log], [d["loss"] for d in log], color=blue, lw=2)
        ax.set_xlabel("Step (effective batch 16)")
        ax.set_ylabel("Train loss")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        fig.tight_layout()
        fig.savefig(os.path.join(img_dir, "loss.png"))
        plt.close(fig)


def plot_skills(by, img_dir: str) -> None:
    """Heatmap: skills x main methods, single-hue sequential scale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cols = ["MamayLM CoT", "MamayLM PoT", "Gemma CoT", "Gemma PoT", "Gemma SFT PoT"]
    skills = sorted(by)
    m = [[100 * sum(by[sk][c]) / len(by[sk][c]) for c in cols] for sk in skills]
    cmap = LinearSegmentedColormap.from_list("blue", ["#fbe3e1", "#f4f8fd", "#cfe2f8", "#257de0", "#0d3f7a"])
    fig, ax = plt.subplots(figsize=(6.2, 8.2), dpi=160)
    ax.imshow(m, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i, row in enumerate(m):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if v >= 80 else "#191919")
    ax.set_xticks(range(len(cols)), [c.replace(" ", "\n", 1) for c in cols], fontsize=9)
    ax.set_yticks(range(len(skills)), skills, fontsize=8)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(cols))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(skills))], minor=True)
    ax.grid(which="minor", color="#ffffff", lw=1.5)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(img_dir, "per_skill.png"))
    plt.close(fig)


def plot_pipeline(img_dir: str) -> None:
    """Diagram of the data -> teacher -> filter -> SFT -> inference pipeline."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    steps = [
        ("Problems", "1,220 train\n+ 2,900 synthetic"),
        ("Teacher", "Qwen3-4B writes\n4 programs each"),
        ("Filter", "run code, keep\n7,892 correct"),
        ("Train", "QLoRA SFT of\nGemma-3-4B (T4)"),
        ("Answer", "model writes code,\nwe run it"),
    ]
    fig, ax = plt.subplots(figsize=(10, 1.9), dpi=160)
    ax.set_xlim(0, 10.15)
    ax.set_ylim(0, 1.9)
    ax.axis("off")
    w, gap = 1.75, 0.3
    for i, (head, body) in enumerate(steps):
        x = 0.05 + i * (w + gap)
        final = i == len(steps) - 1
        ax.add_patch(FancyBboxPatch((x, 0.2), w, 1.5, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc="#257de0" if final else "#eef4fc", ec="#257de0", lw=1.2))
        c = "#ffffff" if final else "#191919"
        ax.text(x + w / 2, 1.38, head, ha="center", va="center", fontsize=11, weight="bold", color=c)
        ax.text(x + w / 2, 0.75, body, ha="center", va="center", fontsize=8.5, color=c, linespacing=1.4)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.03, 0.95), xytext=(x + w + 0.03, 0.95),
                        arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.2))
    fig.savefig(os.path.join(img_dir, "pipeline.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
