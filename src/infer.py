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


def make_generator(args):
    """Return generate(messages_list, n, temperature, max_tokens) -> list[list[str]]."""
    if args.backend == "vllm":
        from vllm import LLM, SamplingParams
        if args.force_fp16:
            import vllm.config.model as vcm
            vcm._FLOAT16_NOT_SUPPORTED_MODELS.clear()
        llm = LLM(model=args.model, dtype=args.dtype, tensor_parallel_size=args.tp,
                  max_model_len=args.max_model_len, gpu_memory_utilization=0.90,
                  limit_mm_per_prompt={"image": 0}, seed=0, **json.loads(args.llm_kwargs))

        def gen_vllm(msgs, n, temp, max_tok):
            sp = SamplingParams(n=n, temperature=temp, top_p=0.95 if temp else 1.0, max_tokens=max_tok, seed=0)
            return [[o.text for o in out.outputs] for out in llm.chat(msgs, sp, use_tqdm=False)]
        return gen_vllm

    from unsloth import FastModel  # must be imported before transformers
    import torch
    model, proc = FastModel.from_pretrained(args.model, max_seq_length=args.max_model_len,
                                            load_in_4bit=args.load_in_4bit, token=os.environ.get("HF_TOKEN"))
    FastModel.for_inference(model)
    tok = getattr(proc, "tokenizer", proc)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    end_ids = [i for i in {tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_turn>")} if isinstance(i, int)]

    def gen_hf(msgs, n, temp, max_tok):
        prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        out: list[list[str]] = [[] for _ in prompts]
        bs = max(1, args.batch_size // n)
        torch.manual_seed(0)
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=max_tok, do_sample=temp > 0,
                                     temperature=temp if temp else None, top_p=0.95 if temp else None,
                                     top_k=None, num_return_sequences=n, eos_token_id=end_ids,
                                     pad_token_id=tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            texts = tok.batch_decode(new, skip_special_tokens=True)
            for k, i in enumerate(idx):
                out[i] = texts[k * n:(k + 1) * n]
            print(f"  batch {b // bs + 1}/{-(-len(order) // bs)}", flush=True)
        return out
    return gen_hf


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
    ap.add_argument("--backend", choices=["unsloth", "vllm"], default="unsloth",
                    help="unsloth: HF generate with Unsloth's float16 fixes for Gemma 3 (T4); "
                         "vllm: needs bfloat16 hardware")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--llm_kwargs", default="{}", help="extra vllm.LLM kwargs as JSON")
    ap.add_argument("--force_fp16", action="store_true",
                    help="vllm only: allow float16 for Gemma 3 (produces garbage on T4, kept for the report)")
    ap.add_argument("--out", default="/kaggle/working" if os.path.exists("/kaggle") else "outputs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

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

    generate = make_generator(args)

    preds: dict[str, dict[str, str]] = {r["id"]: {} for r in rows}
    gen_path = os.path.join(args.out, f"generations_{args.tag}_{args.split}.jsonl")
    summary = []
    with open(gen_path, "w", encoding="utf-8") as gf:
        for name in args.strategies.split(","):
            strat, n, temp, max_tok = STRATS[name]
            msgs = [build_messages(strat, r["statement"], pick_shots(r, pool)) for r in rows]
            t0 = time.time()
            texts = generate(msgs, n, temp, max_tok)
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
