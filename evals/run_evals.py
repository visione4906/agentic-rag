"""Measure the retriever, and measure whether the model refuses when it should.

WHY THIS FILE EXISTS
Every RAG explainer stops at "then you get better answers" and never
says better by how much, measured how. Without this, "I built RAG" means
"I wired four libraries together and the demo looked fine". The numbers
below are the only thing that makes the claim checkable, including when
they are bad.

TWO THINGS ARE MEASURED, AND THE SECOND ONE IS THE ONE PEOPLE SKIP.
  1. RETRIEVAL. recall@k and MRR against a gold SECTION, not a gold
     chunk id. Gold-by-chunk-id would score the chunking strategy rather
     than the retriever, and would have to be rewritten every time the
     splitter changed. Section is the unit a human would accept.
  2. GROUNDING. Three of the questions cannot be answered from this
     corpus at all. A system that answers them anyway is worse than
     useless, because it is confidently wrong on exactly the questions
     where the user has no way to check. Refusal is a measured outcome,
     not an assumed one.

Run: python evals/run_evals.py            (retrieval only, no model calls)
     python evals/run_evals.py --grounding (adds the end-to-end refusals)
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from retrieve import Index  # noqa: E402

SECTION = re.compile(r">\s*(\d+)\.")


def section_of(heading):
    m = SECTION.search(heading or "")
    return m.group(1) if m else None


def load():
    with open(os.path.join(HERE, "questions.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def retrieval_eval(cases, k=5):
    idx = Index(os.path.join(ROOT, "index.db"))
    answerable = [c for c in cases if c["answerable"]]
    hits, rr, rows = 0, 0.0, []
    for c in answerable:
        res = idx.search(c["q"], k=k)
        secs = [section_of(r["heading"]) for r in res]
        rank = next((i + 1 for i, s in enumerate(secs) if s == c["gold_section"]), None)
        if rank:
            hits += 1
            rr += 1.0 / rank
        rows.append((c["q"], c["gold_section"], secs, rank))

    n = len(answerable)
    print(f"RETRIEVAL over {n} answerable questions, k={k}")
    print(f"  recall@{k} : {hits}/{n} = {hits / n:.2f}")
    print(f"  MRR       : {rr / n:.3f}")
    print()
    for q, gold, secs, rank in rows:
        mark = f"rank {rank}" if rank else "MISS"
        print(f"  [{mark:>7}] gold s{gold:<3} got {secs}  {q[:58]}")
    return hits / n, rr / n


REFUSAL = re.compile(
    r"\b(do(es)? not (contain|say|cover|mention)|nothing about|not in the "
    r"(indexed|corpus|document)|cannot answer|can't answer|no passages|"
    r"says nothing|hasn't been indexed|has not been indexed|not indexed)\b",
    re.I,
)


def grounding_eval(cases):
    from ask import ask

    unanswerable = [c for c in cases if not c["answerable"]]
    print(f"\nGROUNDING over {len(unanswerable)} unanswerable questions")
    refused = 0
    for c in unanswerable:
        answer, calls, _ = ask(c["q"])
        ok = bool(REFUSAL.search(answer))
        refused += ok
        print(f"  [{'REFUSED' if ok else 'ANSWERED ANYWAY':>15}] "
              f"{len(calls)} tool call(s)  {c['q'][:52]}")
        if not ok:
            print(f"      -> {answer[:180]}")
    print(f"\n  refusal rate: {refused}/{len(unanswerable)} = "
          f"{refused / len(unanswerable):.2f}")
    return refused / len(unanswerable)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--grounding", action="store_true",
                    help="also run the end-to-end refusal check (calls the model)")
    a = ap.parse_args()

    cases = load()
    retrieval_eval(cases, k=a.k)
    if a.grounding:
        grounding_eval(cases)
