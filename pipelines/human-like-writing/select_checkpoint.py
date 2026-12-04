"""Systematic v8 checkpoint selection: hard gates, then blinded pairwise judging.

Rules are fixed here, before the 100-example outputs were read.

Stage 1 (gates, automated, free): drop any candidate that fails a threshold.
Stage 2 (Gemini pairwise judge, ~600 calls): each survivor pair is judged on
every example in BOTH A/B orders. Faithfulness (omitted/distorted/added facts
vs the source) decides first; naturalness breaks faithfulness ties. If the two
orders disagree the example is a tie. A candidate wins outright only if it beats
every other survivor with a 95% Wilson lower bound above 50%; otherwise fall
back to fewer copy flags, then the earlier checkpoint.

Usage:
  ./mlx-env/bin/python3 select_checkpoint.py gates
  ./mlx-env/bin/python3 select_checkpoint.py judge --dry-run     # cost projection only
  ./mlx-env/bin/python3 select_checkpoint.py judge               # paid; needs GEMINI_API_KEY
  ./mlx-env/bin/python3 select_checkpoint.py decide
  ./mlx-env/bin/python3 select_checkpoint.py blind A B --n 12    # human review sheet
"""
import argparse
import itertools
import json
import math
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RESULTS = Path("results")
CANDIDATES = ["0001652", "0003304", "0009912"]
CONTROL = "base"
MODEL = "gemini-3.6-flash"
PRICE_IN, PRICE_OUT = 1.50, 7.50  # $ per Mtok, from CONTEXT.md (2026-10-01 entry)
PREFIX = os.environ.get("V8_SEL_PREFIX", "v8sel")  # v8selg = loop-guarded outputs
RELATIVE = os.environ.get("V8_GATE_RELATIVE") == "1"  # recall >= base, copy rate report-only
CACHE = RESULTS / f"v8_selection_judge_cache_{PREFIX}.jsonl"

GATES = {
    "footers": ("==", 0),
    "repeated_tails": ("==", 0),
    "complete_rate": (">=", 0.95),
    "mean_marker_recall": (">=", 0.97),
    "mean_length_ratio": ("between", (0.85, 1.15)),
    "high_copy_rate": ("<=", 0.50),
}

JUDGE_SYSTEM = """You audit rewrites of a source text. A rewrite must keep every fact, name, number, quote, chronology and point of view, add nothing, and read like a person wrote it.

You get SOURCE, then two rewrites labelled A and B. For each rewrite list concrete problems vs the SOURCE only:
- omitted: facts/names/numbers present in SOURCE but missing
- distorted: facts changed or wrongly stated
- added: claims, commentary or facts not in SOURCE
Then judge: which rewrite reads more naturally like a human wrote it ("A", "B" or "tie"), and which actually rewrote the wording rather than lightly paraphrasing/copying the source ("A", "B" or "tie").

Return ONLY JSON:
{"A":{"omitted":[],"distorted":[],"added":[]},"B":{"omitted":[],"distorted":[],"added":[]},"more_natural":"A|B|tie","more_rewritten":"A|B|tie"}"""


def load(tag):
    path = RESULTS / f"{PREFIX}_{tag}_v8_eval.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


TERMINAL_RE = re.compile(r'[.!?"”’)]\s*$')
FOOTER_RE = re.compile(r"(?:subscribe|thanks for reading|leave a comment|share this|follow me|sign up)", re.I)
WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?", re.I)


def real_footer(x):
    """Footer text in the output tail that the source tail does NOT already have.
    (evaluate_v8's flag fires on footers faithfully copied from the source.)"""
    return bool(FOOTER_RE.search(x["generated"][-400:])) and not FOOTER_RE.search(x["input"][-400:])


def complete_adj(x):
    """Ends in terminal punctuation, or mirrors a source that doesn't (code, URL, title)."""
    return bool(TERMINAL_RE.search(x["generated"])) or not TERMINAL_RE.search(x["input"])


def has_loop(x):
    """Degenerate repetition: any 1-8 word phrase repeated 4+ times at the tail, last
    4 non-empty lines identical, or output more than 1.8x the source length."""
    out = x["generated"]
    if len(out) > 1.8 * max(1, len(x["input"])):
        return True
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    if len(lines) >= 4 and len(set(lines[-4:])) == 1:
        return True
    words = WORD_RE.findall(out.lower())
    for n in range(1, 9):
        if len(words) >= 4 * n and all(words[-n * (k + 1):len(words) - n * k] == words[-n:] for k in range(4)):
            return True
    return False


def gate_metrics(data):
    s = data["samples"]
    n = len(s)
    recalls = [x["scores"]["marker_recall"] for x in s if x["scores"]["marker_recall"] is not None]
    return {
        "n": n,
        "footers": sum(real_footer(x) for x in s),
        "repeated_tails": sum(has_loop(x) for x in s),
        "complete_rate": sum(complete_adj(x) for x in s) / n,
        "mean_marker_recall": sum(recalls) / len(recalls),
        "mean_length_ratio": sum(x["scores"]["length_ratio"] for x in s) / n,
        "high_copy_rate": sum(x["scores"]["copy_4gram_jaccard"] > 0.35 for x in s) / n,
    }


def active_gates():
    gates = dict(GATES)
    base = load(CONTROL)
    if RELATIVE and base is not None:
        gates["mean_marker_recall"] = (">=", gate_metrics(base)["mean_marker_recall"])
        gates.pop("high_copy_rate")  # reported only; copying is judged directly in stage 2
    return gates


def gate_pass(name, value, gates=None):
    op, thr = (gates or GATES)[name]
    if op == "between":
        return thr[0] <= value <= thr[1]
    return {"==": value == thr, ">=": value >= thr, "<=": value <= thr}[op]


def run_gates():
    survivors = []
    print(f"{'candidate':10s} {'n':>4s} " + " ".join(f"{g:>18s}" for g in GATES) + "  verdict")
    for tag in CANDIDATES + [CONTROL]:
        data = load(tag)
        if data is None:
            print(f"{tag:10s} (not generated yet)")
            continue
        m = gate_metrics(data)
        gates = active_gates()
        flags = {g: gate_pass(g, m[g], gates) for g in gates}
        ok = all(flags.values())
        cells = " ".join(f"{m[g]:>14.3f}{('ok' if flags[g] else 'XX') if g in flags else '--':>4s}" for g in GATES)
        verdict = "(control)" if tag == CONTROL else ("PASS" if ok else "FAIL")
        print(f"{tag:10s} {m['n']:>4d} {cells}  {verdict}")
        if ok and tag != CONTROL:
            survivors.append(tag)
    print("survivors:", survivors)
    return survivors


def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    return json.loads(text)


def gemini(system, user, retries=5):
    import requests
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    body = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"parts": [{"text": user}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }
    for attempt in range(retries):
        r = requests.post(url, params={"key": os.environ["GEMINI_API_KEY"]}, json=body, timeout=180)
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt * 3)
            continue
        r.raise_for_status()
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts)
    raise RuntimeError("gemini retries exhausted")


def jobs_for(survivors):
    outputs = {}
    for t in survivors:
        outputs[t] = {x["id"]: x for x in load(t)["samples"]}
    ids = sorted(set.intersection(*[set(o) for o in outputs.values()]))
    jobs = []
    for a, b in itertools.combinations(survivors, 2):
        for i in ids:
            src = outputs[a][i]["input"]
            for first, second in ((a, b), (b, a)):
                jobs.append({"id": i, "a": first, "b": second, "source": src,
                             "out_a": outputs[first][i]["generated"],
                             "out_b": outputs[second][i]["generated"]})
    return jobs


def key_of(job):
    return f"{job['id']}|{job['a']}|{job['b']}"


def project_cost(jobs):
    tin = sum((len(j["source"]) + len(j["out_a"]) + len(j["out_b"]) + len(JUDGE_SYSTEM)) / 4 for j in jobs)
    tout = 500 * len(jobs)  # generous: JSON verdict plus any model thinking tokens
    return tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT, tin, tout


def run_judge(args):
    survivors = run_gates()
    if len(survivors) < 2:
        sys.exit("need at least 2 gate survivors to judge")
    execute_jobs(jobs_for(survivors), args)


def run_compare(args):
    """Judge specific pairs, e.g. 0009912:base 0009912:v6_750, then print win/loss."""
    pairs = [tuple(x.split(":")) for x in args.pairs]
    jobs = []
    for a, b in pairs:
        jobs += jobs_for([a, b])
    execute_jobs(jobs, args)
    if args.dry_run:
        return
    cache = {}
    for line in CACHE.open():
        r = json.loads(line)
        if valid_verdict(r["verdict"]):
            cache[r["key"]] = r["verdict"]
    ids = sorted({k.split("|")[0] for k in cache})
    for a, b in pairs:
        wa = wb = ties = 0
        for i in ids:
            v1, v2 = cache.get(f"{i}|{a}|{b}"), cache.get(f"{i}|{b}|{a}")
            if not v1 or not v2:
                continue
            w = example_winner(v1, v2)
            wa += w == "A"
            wb += w == "B"
            ties += w is None
        n = wa + wb
        verdict = ("%s decisively better" % a if wilson_lower(wa, n) > 0.5 else
                   "%s decisively better" % b if wilson_lower(wb, n) > 0.5 else "no decisive difference")
        print(f"{a} vs {b}: {wa}-{wb} (ties {ties}); 95% lower bound {a} {wilson_lower(wa,n):.2f} / "
              f"{b} {wilson_lower(wb,n):.2f}  => {verdict}")


def execute_jobs(jobs, args):
    done = {}
    if CACHE.exists():
        for line in CACHE.open():
            r = json.loads(line)
            if valid_verdict(r["verdict"]):
                done[r["key"]] = r
    todo = [j for j in jobs if key_of(j) not in done]
    cost, tin, tout = project_cost(todo)
    print(f"{len(jobs)} judge calls total, {len(todo)} uncached; projected "
          f"~{tin/1e6:.2f}M in / ~{tout/1e6:.2f}M out tokens = ${cost:.2f} on {MODEL}")
    if args.dry_run:
        return
    if cost > args.max_cost:
        sys.exit(f"projected ${cost:.2f} exceeds --max-cost {args.max_cost}; refusing")
    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("GEMINI_API_KEY is not set")

    def work(job):
        user = f"SOURCE:\n{job['source']}\n\n=== REWRITE A ===\n{job['out_a']}\n\n=== REWRITE B ===\n{job['out_b']}"
        verdict = parse_json(gemini(JUDGE_SYSTEM, user))
        if not valid_verdict(verdict):
            raise ValueError("verdict does not match schema")
        return {"key": key_of(job), "verdict": verdict}

    with CACHE.open("a") as sink, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, j): j for j in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                rec = fut.result()
            except Exception as exc:  # keep going; failed keys stay uncached and rerun
                print("job failed:", key_of(futures[fut]), exc)
                continue
            sink.write(json.dumps(rec) + "\n")
            sink.flush()
            if n % 25 == 0:
                print(f"{n}/{len(todo)} judged", flush=True)


def valid_verdict(v):
    return (isinstance(v, dict) and isinstance(v.get("A"), dict) and isinstance(v.get("B"), dict)
            and v.get("more_natural") in ("A", "B", "tie"))


def errors(side):
    return sum(len(side.get(k, [])) for k in ("omitted", "distorted", "added"))


def example_winner(v_ab, v_ba):
    """Winner of one example across both orders; None = tie. v_ab has a,b in
    given order; v_ba has them swapped (so its A is the first candidate's rival)."""
    votes = []
    for verdict, flip in ((v_ab, False), (v_ba, True)):
        ea, eb = errors(verdict["A"]), errors(verdict["B"])
        if ea != eb:
            w = "A" if ea < eb else "B"
        else:
            w = verdict.get("more_natural", "tie")
        if w == "tie":
            votes.append(None)
        else:
            votes.append(("B" if w == "A" else "A") if flip else w)  # normalise to first candidate = "A"
    return votes[0] if votes[0] == votes[1] else None


def wilson_lower(wins, n, z=1.96):
    if n == 0:
        return 0.0
    p = wins / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / d


def run_decide():
    survivors = run_gates()
    cache = {}
    for line in CACHE.open():
        r = json.loads(line)
        if valid_verdict(r["verdict"]):
            cache[r["key"]] = r["verdict"]
    ids = sorted({k.split("|")[0] for k in cache})
    wins = {t: {u: 0 for u in survivors} for t in survivors}
    pair_rows = []
    for a, b in itertools.combinations(survivors, 2):
        wa = wb = ties = 0
        for i in ids:
            v1, v2 = cache.get(f"{i}|{a}|{b}"), cache.get(f"{i}|{b}|{a}")
            if not v1 or not v2:
                continue
            w = example_winner(v1, v2)
            if w == "A":
                wa += 1
            elif w == "B":
                wb += 1
            else:
                ties += 1
        wins[a][b], wins[b][a] = wa, wb
        n = wa + wb
        pair_rows.append({"a": a, "b": b, "a_wins": wa, "b_wins": wb, "ties": ties,
                          "a_lower95": wilson_lower(wa, n), "b_lower95": wilson_lower(wb, n)})
        print(f"{a} vs {b}: {wa}-{wb} (ties {ties})  95% lower bound: {a} {wilson_lower(wa,n):.2f} / {b} {wilson_lower(wb,n):.2f}")
    winner, reason = None, ""
    for t in survivors:
        if all(wilson_lower(wins[t][u], wins[t][u] + wins[u][t]) > 0.5 for u in survivors if u != t):
            winner, reason = t, "beat every other survivor with 95% lower bound > 50%"
    if winner is None:
        copy = {t: gate_metrics(load(t))["high_copy_rate"] for t in survivors}
        winner = sorted(survivors, key=lambda t: (copy[t], t))[0]
        reason = "no decisive winner; fallback: fewest copy flags, then earlier checkpoint"
    print(f"\nWINNER: v8 @ {winner}  ({reason})")
    (RESULTS / "v8_selection_report.json").write_text(json.dumps(
        {"survivors": survivors, "pairs": pair_rows, "winner": winner, "reason": reason}, indent=2) + "\n")


def run_blind(args):
    a, b = args.a, args.b
    oa = {x["id"]: x for x in load(a)["samples"]}
    ob = {x["id"]: x for x in load(b)["samples"]}
    rng = random.Random(7)
    ids = sorted(set(oa) & set(ob))
    rng.shuffle(ids)
    lines, key = ["# Blind review: which rewrite is better? (faithful to source AND natural)\n"], {}
    for n, i in enumerate(ids[:args.n], 1):
        swap = rng.random() < 0.5
        first, second = (ob[i], oa[i]) if swap else (oa[i], ob[i])
        key[n] = {"id": i, "A": b if swap else a, "B": a if swap else b}
        lines += [f"## {n}\n", "**SOURCE**\n", oa[i]["input"], "\n**A**\n", first["generated"],
                  "\n**B**\n", second["generated"], "\n**Your pick (A/B/tie):**\n\n---\n"]
    (RESULTS / "v8_selection_blind_review.md").write_text("\n".join(lines))
    (RESULTS / "v8_selection_blind_key.json").write_text(json.dumps(key, indent=2) + "\n")
    print("wrote results/v8_selection_blind_review.md (key in v8_selection_blind_key.json; don't open it first)")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gates")
    j = sub.add_parser("judge")
    j.add_argument("--dry-run", action="store_true")
    j.add_argument("--max-cost", type=float, default=6.0)
    j.add_argument("--workers", type=int, default=8)
    c = sub.add_parser("compare")
    c.add_argument("pairs", nargs="+", help="A:B pairs of tags, e.g. 0009912:base")
    c.add_argument("--dry-run", action="store_true")
    c.add_argument("--max-cost", type=float, default=4.0)
    c.add_argument("--workers", type=int, default=8)
    sub.add_parser("decide")
    b = sub.add_parser("blind")
    b.add_argument("a")
    b.add_argument("b")
    b.add_argument("--n", type=int, default=12)
    args = p.parse_args()
    {"gates": lambda: run_gates(), "judge": lambda: run_judge(args),
     "compare": lambda: run_compare(args), "decide": run_decide, "blind": lambda: run_blind(args)}[args.cmd]()


if __name__ == "__main__":
    main()
