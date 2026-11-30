"""Generate verified program-of-thought solutions with an open teacher (Qwen3).

The teacher gets the same PoT prompt as the student. We execute its code and keep
only solutions whose result equals the reference answer (rejection sampling).
Problems come from train.csv without the validation split, plus synthetic ones.

  python teacher.py --model Qwen/Qwen3-4B --shard 0 --nshards 2 --out sft_0.jsonl
"""
from __future__ import annotations

import argparse
import json
import os

from common import build_messages, extract_code, format_answer, run_codes, val_split
from infer import find_data_dir, read_csv
from synth import generate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--keep", type=int, default=2)
    ap.add_argument("--synth_per_skill", type=int, default=150)
    ap.add_argument("--out", default="sft.jsonl")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    train = read_csv(os.path.join(find_data_dir(), "train.csv"))
    vids = val_split(train)
    rows = [dict(r, source="train") for r in train if r["id"] not in vids]
    rows += [dict(r, source="synth") for r in generate(args.synth_per_skill, seed=0)]
    rows = rows[args.shard::args.nshards]
    print(f"shard {args.shard}: {len(rows)} problems", flush=True)

    llm = LLM(model=args.model, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.9, seed=args.shard)
    sp = SamplingParams(n=args.n, temperature=0.7, top_p=0.9, max_tokens=1024, seed=args.shard)
    msgs = [build_messages("pot", r["statement"]) for r in rows]
    outs = llm.chat(msgs, sp, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})

    texts = [[o.text for o in out.outputs] for out in outs]
    vals = run_codes([extract_code(t) for ts in texts for t in ts])
    kept = solved = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for i, (r, ts) in enumerate(zip(rows, texts)):
            good, seen = [], set()
            for j, t in enumerate(ts):
                v = vals[i * args.n + j]
                if v is None or not extract_code(t):
                    continue
                if format_answer(v, r["statement"]) != r["answer"]:
                    continue
                if "<think>" in t or t in seen:
                    continue
                seen.add(t)
                good.append(t)
            solved += bool(good)
            for t in good[: args.keep]:
                f.write(json.dumps({"id": r["id"], "skill": r["skill"], "source": r["source"],
                                    "statement": r["statement"], "answer": r["answer"],
                                    "messages": msgs[i] + [{"role": "assistant", "content": t.strip()}]},
                                   ensure_ascii=False) + "\n")
                kept += 1
    print(f"shard {args.shard}: solved {solved}/{len(rows)} ({solved / len(rows):.3f}), kept {kept} solutions")


if __name__ == "__main__":
    main()
