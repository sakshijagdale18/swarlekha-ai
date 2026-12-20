"""Evaluate the AI parser on labelled sentences.

Usage:  python eval.py
Reads eval_cases.jsonl (one JSON object per line) and prints per-field accuracy,
separately for the "dev" set (you may tune the prompt on it) and the "test" set
(do NOT tune on it), plus every failure for error analysis.
"""
import asyncio
import json
from collections import defaultdict
from pathlib import Path

from main import parse_transcript

FIELDS = ("customer", "total", "payment")
PAUSE_SECONDS = 7  # keeps the free tier under its tokens-per-minute limit


def same_name(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a.strip().lower() == b.strip().lower()


async def main() -> None:
    path = Path(__file__).parent / "eval_cases.jsonl"
    with open(path, encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]

    hits = defaultdict(int)    # (split, field) -> correct
    totals = defaultdict(int)  # (split, field) -> count
    failures = []

    for i, case in enumerate(cases, 1):
        split = case.get("split", "dev")
        print(f"[{i}/{len(cases)}] {case['text'][:60]}", flush=True)
        try:
            bill = await parse_transcript(case["text"], case.get("lang", "hi-IN"))
            got = {"customer": bill.customer, "total": bill.total, "payment": bill.payment}
        except Exception as exc:  # count as a miss on every field
            got = {f: "<error>" for f in FIELDS}
            failures.append((split, case["text"], "error", str(exc)[:200], ""))
        exp = case["expected"]
        for field in FIELDS:
            totals[(split, field)] += 1
            ok = same_name(got[field], exp[field]) if field == "customer" else got[field] == exp[field]
            if ok:
                hits[(split, field)] += 1
            else:
                failures.append((split, case["text"], field, got[field], exp[field]))
        await asyncio.sleep(PAUSE_SECONDS)

    for split in ("dev", "test"):
        n = totals[(split, "customer")]
        if not n:
            continue
        print(f"\n== {split.upper()} set: {n} cases ==")
        for field in FIELDS:
            h, t = hits[(split, field)], totals[(split, field)]
            print(f"  {field:9s} {h}/{t}  ({100 * h / t:.0f}%)")

    print("\nFailures:")
    for split, text, field, got, exp in failures:
        print(f"  ({split}) [{field}] {text}\n      got={got!r} expected={exp!r}")


if __name__ == "__main__":
    asyncio.run(main())