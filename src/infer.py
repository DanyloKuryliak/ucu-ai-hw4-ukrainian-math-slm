"""Batched inference with vLLM for several prompting strategies.

Usage (Kaggle or any CUDA machine):
  python infer.py --model INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 --split val \
      --strategies direct,cot,fewshot,pot,pot_sc --tag mamay
  python infer.py --model <path-or-hf-id> --split test --strategies pot_sc --tag final

Outputs (in --out): generations_<tag>_<split>.jsonl, results_<tag>_<split>.csv
(per-row predictions), and for --split val a per-skill accuracy table.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from collections import defaultdict

from common import (  # noqa: F401  (inlined on Kaggle)
    build_messages, extract_answer, extract_code, format_answer, majority,
    run_codes, val_split,
)

COMP = "ukrainian-school-math-slm-hw4-ucu-ai-2026"


def find_data_dir() -> str:
    for d in (f"/kaggle/input/{COMP}", f"/kaggle/input/competitions/{COMP}", "data", "../data", "../../data"):
        if os.path.exists(os.path.join(d, "train.csv")):
            return d
    raise FileNotFoundError("train.csv not found")


def read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick_shots(row: dict, pool: dict[str, list[dict]], k: int = 3) -> list[dict]:
    cands = pool.get(row["skill"], [])
    rng = random.Random(row["id"])
    return rng.sample(cands, min(k, len(cands)))


STRATS = {
    # name: (prompt strategy, n samples, temperature, max_tokens)
    "direct": ("direct", 1, 0.0, 64),
    "cot": ("cot", 1, 0.0, 1024),
    "fewshot": ("fewshot", 1, 0.0, 1024),
    "pot": ("pot", 1, 0.0, 1024),
    "cot_sc": ("cot", 5, 0.7, 1024),
    "pot_sc": ("pot", 5, 0.7, 1024),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--strategies", default="direct,cot,fewshot,pot,pot_sc")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--out", default="/kaggle/working" if os.path.exists("/kaggle") else "outputs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from vllm import LLM, SamplingParams

    data_dir = find_data_dir()
    train = read_csv(os.path.join(data_dir, "train.csv"))
    vids = val_split(train)
    pool: dict[str, list[dict]] = defaultdict(list)
    for r in train:
        if r["id"] not in vids:
            pool[r["skill"]].append(r)
    rows = [r for r in train if r["id"] in vids] if args.split == "val" else read_csv(os.path.join(data_dir, "test.csv"))
    if args.limit:
        rows = rows[: args.limit]
    print(f"{len(rows)} rows, split={args.split}", flush=True)

    llm = LLM(model=args.model, dtype=args.dtype, tensor_parallel_size=args.tp,
              max_model_len=args.max_model_len, gpu_memory_utilization=0.90,
              limit_mm_per_prompt={"image": 0}, seed=0)

    preds: dict[str, dict[str, str]] = {r["id"]: {} for r in rows}
    gen_path = os.path.join(args.out, f"generations_{args.tag}_{args.split}.jsonl")
    summary = []
    with open(gen_path, "w", encoding="utf-8") as gf:
        for name in args.strategies.split(","):
            strat, n, temp, max_tok = STRATS[name]
            sp = SamplingParams(n=n, temperature=temp, top_p=0.95 if temp else 1.0, max_tokens=max_tok, seed=0)
            msgs = [build_messages(strat, r["statement"], pick_shots(r, pool)) for r in rows]
            t0 = time.time()
            outs = llm.chat(msgs, sp, use_tqdm=False)
            texts = [[o.text for o in out.outputs] for out in outs]
            if strat == "pot":
                flat = [extract_code(t) for ts in texts for t in ts]
                vals_flat = run_codes(flat)
                # fall back to an answer stated in text if the code did not run
                vals_flat = [v if v is not None else extract_answer(t)
                             for v, t in zip(vals_flat, [t for ts in texts for t in ts])]
                vals = [vals_flat[i * n:(i + 1) * n] for i in range(len(rows))]
            else:
                vals = [[extract_answer(t) for t in ts] for ts in texts]
            dt = time.time() - t0
            correct = 0
            empty = sum(1 for ts in texts if not ts[0].strip())
            for r, ts, vs in zip(rows, texts, vals):
                pred = format_answer(majority(vs), r["statement"])
                preds[r["id"]][name] = pred
                ok = args.split == "val" and pred == r["answer"]
                correct += ok
                gf.write(json.dumps({"id": r["id"], "skill": r["skill"], "strategy": name, "pred": pred,
                                     "gold": r.get("answer"), "texts": ts}, ensure_ascii=False) + "\n")
            line = f"[{args.tag}] {name}: {dt:.0f}s, empty={empty}"
            if args.split == "val":
                line += f", acc={correct / len(rows):.4f}"
            print(line, flush=True)
            summary.append(line)

    names = args.strategies.split(",")
    res_path = os.path.join(args.out, f"results_{args.tag}_{args.split}.csv")
    with open(res_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "skill", "gold"] + names)
        for r in rows:
            w.writerow([r["id"], r["skill"], r.get("answer", "")] + [preds[r["id"]][s] for s in names])

    if args.split == "val":
        by_skill = defaultdict(lambda: defaultdict(list))
        for r in rows:
            for s in names:
                by_skill[r["skill"]][s].append(preds[r["id"]][s] == r["answer"])
        with open(os.path.join(args.out, f"per_skill_{args.tag}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["skill", "n"] + names)
            for sk in sorted(by_skill):
                w.writerow([sk, len(by_skill[sk][names[0]])] +
                           [f"{sum(v) / len(v):.3f}" for v in (by_skill[sk][s] for s in names)])
    else:
        for s in names:
            with open(os.path.join(args.out, f"submission_{args.tag}_{s}.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "answer"])
                for r in rows:
                    w.writerow([r["id"], preds[r["id"]][s]])
    print("\n".join(summary))


if __name__ == "__main__":
    main()
