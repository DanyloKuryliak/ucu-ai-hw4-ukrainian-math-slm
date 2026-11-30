"""Re-score saved generations offline (no GPU): python rescore.py generations_*.jsonl"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

from common import extract_answer, extract_code, format_answer, majority, run_codes


def rescore(path: str) -> dict[str, float]:
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    stmts = {}
    try:
        import csv
        import os
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, "..", "..", "data", "train.csv"), encoding="utf-8") as f:
            stmts = {r["id"]: r["statement"] for r in csv.DictReader(f)}
    except OSError:
        pass
    acc = defaultdict(list)
    for strat in dict.fromkeys(r["strategy"] for r in rows):
        rs = [r for r in rows if r["strategy"] == strat]
        if strat.startswith("pot"):
            flat = [t for r in rs for t in r["texts"]]
            vals = run_codes([extract_code(t) for t in flat])
            vals = [v if v is not None else extract_answer(t) for v, t in zip(vals, flat)]
        else:
            vals = [extract_answer(t) for r in rs for t in r["texts"]]
        i = 0
        for r in rs:
            k = len(r["texts"])
            r["pred"] = format_answer(majority(vals[i:i + k]), stmts.get(r["id"], ""))
            i += k
            acc[strat].append(r["pred"] == r["gold"])
    return {s: sum(v) / len(v) for s, v in acc.items()}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, {s: round(a, 4) for s, a in rescore(p).items()})
