"""Phase 5 evaluation runner. Each step is resumable (finished claims are skipped).

    python -m src.eval.evaluate sample                    # fixed 60-claim stratified test sample
    python -m src.eval.evaluate classifier                # classifier-alone baseline (free)
    python -m src.eval.evaluate single  [--limit N]       # single-prompt LLM baseline
    python -m src.eval.evaluate system --tag full --cap 1 [--limit N] [--max-tokens T]
    python -m src.eval.evaluate system --tag nochallenge --cap 0
    python -m src.eval.evaluate consistency --repeats 2   # extra uncached runs of 10 claims
    python -m src.eval.evaluate report                    # metrics -> results/

v2 (after Phase 5; develop on VAL, then one test run):
    python -m src.eval.evaluate sample --split val --n 40
    python -m src.eval.evaluate system --split val --version v1 --tag val_v1 --cap 0
    python -m src.eval.evaluate system --split val --version v2 --tag val_v2 --cap 0
    python -m src.eval.evaluate compare --split val --tags val_v1 val_v2

Labels are read here, by the evaluator, only to score finished decisions. They never enter
any agent prompt or tool (claim_store strips them).
"""
import argparse
import csv
import json
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.paths import DATA, ROOT

warnings.filterwarnings("ignore")
EVAL_RUNS = ROOT / "runs" / "eval"
RESULTS = ROOT / "results"
SAMPLE = DATA / "eval_sample.csv"


def _sample_path(split: str) -> Path:
    return SAMPLE if split == "test" else DATA / f"eval_sample_{split}.csv"
SEED = 42


def labels(split: str = "test") -> dict[str, int]:
    df = pd.read_csv(DATA / f"{split}.csv", keep_default_na=False, usecols=["claim_id", "fraud_reported"])
    return dict(zip(df["claim_id"], (df["fraud_reported"] == "Y").astype(int)))


def sample_ids(consistency_only=False, split: str = "test") -> list[str]:
    s = pd.read_csv(_sample_path(split))
    return s[s["consistency"] == 1]["claim_id"].tolist() if consistency_only else s["claim_id"].tolist()


# ---------------- steps ----------------

def cmd_sample(n=60, n_consistency=10, split="test"):
    test = pd.read_csv(DATA / f"{split}.csv", keep_default_na=False, usecols=["claim_id", "fraud_reported"])
    sample, _ = train_test_split(test, train_size=n, stratify=test["fraud_reported"], random_state=SEED)
    out = pd.DataFrame({"claim_id": sorted(sample["claim_id"])})
    out["consistency"] = 0
    if n_consistency:
        cons, _ = train_test_split(sample, train_size=n_consistency, stratify=sample["fraud_reported"], random_state=SEED)
        out["consistency"] = out["claim_id"].isin(cons["claim_id"]).astype(int)
    out.to_csv(_sample_path(split), index=False)   # labels deliberately not stored here
    print(f"sample: {len(out)} claims ({(sample.fraud_reported == 'Y').sum()} fraud), "
          f"consistency subset: {out.consistency.sum()} -> {_sample_path(split)}")


def cmd_classifier():
    from sklearn.metrics import average_precision_score
    from src.eval.metrics import decision_metrics
    from src.tools.claim_store import get_claim
    from src.tools.fraud import score_claim
    y = labels()
    cfg = json.loads((ROOT / "models" / "fraud_config.json").read_text())
    scores = {cid: score_claim(get_claim(cid))["fraud_score"] for cid in y}
    def rows(ids):
        return [{"claim_id": c, "label": y[c], "escalated": False,
                 "decision": "investigate" if scores[c] >= cfg["threshold"] else "approve"} for c in ids]
    ids_all, ids_sample = list(y), sample_ids()
    out = {
        "threshold": cfg["threshold"],
        "test_full": {**decision_metrics(rows(ids_all)),
                      "pr_auc": round(average_precision_score([y[c] for c in ids_all], [scores[c] for c in ids_all]), 3)},
        "test_sample": {**decision_metrics(rows(ids_sample)),
                        "pr_auc": round(average_precision_score([y[c] for c in ids_sample], [scores[c] for c in ids_sample]), 3)},
        "scores": scores,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "classifier.json").write_text(json.dumps(out, indent=1))
    for k in ("test_full", "test_sample"):
        m = out[k]["strict_escalated_excluded"]
        print(f"{k:12s} n={m['n']} P={m['precision']} R={m['recall']} F1={m['f1']} PR-AUC={out[k]['pr_auc']}")


def _run_many(ids, out_dir: Path, fn, workers: int, max_tokens: int | None):
    """Run fn(claim_id) -> dict for unfinished ids, `workers` at a time, saving each result.
    Stops starting new claims once billed tokens in this invocation exceed max_tokens."""
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in ids if not (out_dir / f"{c}.json").exists()]
    print(f"{len(ids) - len(todo)} already done, {len(todo)} to run -> {out_dir}")
    spent = 0
    for i in range(0, len(todo), workers):
        if max_tokens and spent >= max_tokens:
            print(f"STOPPED: token budget {max_tokens} reached ({spent} used). Re-run to continue.")
            return spent
        chunk = todo[i:i + workers]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for cid, res in zip(chunk, pool.map(fn, chunk)):
                (out_dir / f"{cid}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
                tokens = res.get("totals", {}).get("tokens", res.get("tokens", 0))
                spent += tokens
                print(f"  {cid}: {res.get('outcome', '')} {res.get('final_decision') or res.get('decision') or ''} "
                      f"| {tokens} tokens | total {spent}", flush=True)
    return spent


def cmd_single(limit, workers, max_tokens):
    from src.agents.agents import run_single_prompt
    def fn(cid):
        r = run_single_prompt(cid)
        return {"claim_id": cid, "valid": r.valid, "decision": (r.output or {}).get("decision"),
                "output": r.output, "tokens": r.tokens, "llm_calls": r.llm_calls, "seconds": r.seconds, "error": r.error}
    spent = _run_many(sample_ids()[:limit], EVAL_RUNS / "single", fn, workers, max_tokens)
    print(f"billed tokens this run: {spent}")


def cmd_system(tag, cap, limit, workers, max_tokens, split="test", version="v2"):
    os.environ["CHALLENGE_ROUNDS"] = str(cap)
    os.environ["SYSTEM_VERSION"] = version
    from src.harness.graph import build_graph
    from src.harness.run import review_claim
    graph = build_graph()
    print(f"split={split} version={version} cap={cap}")
    spent = _run_many(sample_ids(split=split)[:limit], EVAL_RUNS / tag, lambda cid: review_claim(cid, graph),
                      workers, max_tokens)
    print(f"billed tokens this run: {spent}")


def cmd_consistency(repeats, workers, max_tokens):
    os.environ["LLM_CACHE"] = "0"           # fresh LLM calls; run 0 is the cached 'full' run
    os.environ["CHALLENGE_ROUNDS"] = "1"
    os.environ["SYSTEM_VERSION"] = "v1"     # Phase 5 consistency study was on v1
    from src.harness.graph import build_graph
    from src.harness.run import review_claim
    graph = build_graph()
    for k in range(1, repeats + 1):
        _run_many(sample_ids(consistency_only=True), EVAL_RUNS / f"consistency_r{k}",
                  lambda cid: review_claim(cid, graph), workers, max_tokens)


# ---------------- report ----------------

def _load(dirname) -> dict[str, dict]:
    d = EVAL_RUNS / dirname
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))} if d.exists() else {}


def _facts(traces):
    from src.tools.claim_store import get_claim
    from src.tools.damage import typical_range_deviation
    from src.tools.fraud import score_claim
    facts = {}
    for t in traces:
        c = get_claim(t["claim_id"])
        facts[t["claim_id"]] = {
            "fraud_band": score_claim(c)["band"],
            "any_above_range": typical_range_deviation(c)["any_above_range"],
            "incident_type": c["incident_type"],
            "intake_red_flags": (t["state"]["intake"] or {}).get("red_flags", []),
        }
    return facts


def _system_rows(results, y):
    return [{"claim_id": c, "label": y[c], "escalated": r["outcome"] == "escalated",
             "decision": r["final_decision"]} for c, r in results.items()]


def _scoring_sheet(full: dict, n=12):
    rng = np.random.default_rng(SEED)
    by_outcome = {}
    for cid, r in full.items():
        by_outcome.setdefault(r["final_decision"] or r["outcome"], []).append(cid)
    picked = []
    while len(picked) < min(n, len(full)):
        for group in by_outcome.values():
            left = [c for c in group if c not in picked]
            if left and len(picked) < n:
                picked.append(left[rng.integers(len(left))])
    path = RESULTS / "explanation_scoring.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "outcome", "explanation", "key_reasons",
                    "A_clarity_1to5", "A_correctness_1to5", "A_evidence_use_1to5",
                    "B_clarity_1to5", "B_correctness_1to5", "B_evidence_use_1to5", "comments"])
        for cid in picked:
            r = full[cid]
            sup = r["state"]["supervisor"] or {}
            w.writerow([cid, r["final_decision"] or r["outcome"], sup.get("explanation", ""),
                        " | ".join(sup.get("key_reasons", [])), "", "", "", "", "", "", ""])
    return path


EXAMPLES = {"C0183": "fraud correctly sent to investigate, with a challenge round",
            "C0008": "honest claim sent to investigate because of the late-filing rule (false alarm)",
            "C0294": "Intake crashed and rework recovered it, but the claim is a missed fraud (all signals looked clean)"}


def _per_claim_table(full, nochal, single, clf, y, v2=None):
    """One row per claim: label, each system's decision, agent verdicts, cost. Lets the notebook
    and the final report work from results/ alone."""
    rows = []
    for cid, r in sorted(full.items()):
        rep = r["state"]["reports"]
        phase_tokens = {}
        for e in r["events"]:
            if e["type"] == "agent_run":
                key = e["phase"].split("-")[0]
                phase_tokens[key] = phase_tokens.get(key, 0) + e.get("tokens", 0)
        rows.append({
            "claim_id": cid, "fraud_label": y[cid],
            "classifier": "investigate" if clf["scores"][cid] >= clf["threshold"] else "approve",
            "fraud_score": round(clf["scores"][cid], 3),
            "single_prompt": (single.get(cid) or {}).get("decision") or "server_failure",
            "multi_agent": r["final_decision"] or r["outcome"],
            "multi_agent_no_challenge": (nochal.get(cid) or {}).get("final_decision") or (nochal.get(cid) or {}).get("outcome"),
            **{f"{a}_verdict": (rep.get(a) or {}).get("verdict") for a in ("policy", "damage", "fraud")},
            "challenge_rounds": r["challenge_rounds"], "reworks": len(r["reworks"]),
            "tokens": r["totals"]["tokens"], "seconds": round(r["seconds"], 1),
            **{f"tokens_{k}": v for k, v in phase_tokens.items()},
            **({"multi_agent_v2": v2[cid]["final_decision"] or v2[cid]["outcome"],
                **{f"v2_{a}_verdict": (v2[cid]["state"]["reports"].get(a) or {}).get("verdict")
                   for a in ("policy", "damage", "fraud")},
                "v2_llm_calls": v2[cid]["totals"]["llm_calls"]} if v2 and cid in v2 else {}),
        })
    pd.DataFrame(rows).fillna(0).to_csv(RESULTS / "per_claim.csv", index=False)


def _copy_examples(full, v2=None):
    d = RESULTS / "examples"
    d.mkdir(exist_ok=True)
    for cid, why in EXAMPLES.items():
        if cid in full:
            (d / f"{cid}.json").write_text(json.dumps({"why_chosen": why, **full[cid]}, indent=1, default=str),
                                           encoding="utf-8")
    v2_examples = {"C0008": "v2: the same late-filing claim now ends in request_documents",
                   "C0431": "v2: a challenge round made the Fraud agent revise its verdict (honest claim, approved)"}
    for cid, why in v2_examples.items():
        if v2 and cid in v2:
            (d / f"{cid}_v2.json").write_text(json.dumps({"why_chosen": why, **v2[cid]}, indent=1, default=str),
                                              encoding="utf-8")


def _export_traces():
    """Copy finished traces into results/traces/ (runs/ is git-ignored) so the Streamlit app
    can replay them on any machine."""
    import shutil
    for src, dst in (("full", "test_v1"), ("test_v2", "test_v2"), ("val_v1", "val_v1"), ("val_v2", "val_v2")):
        d = EVAL_RUNS / src
        if d.exists():
            out = RESULTS / "traces" / dst
            out.mkdir(parents=True, exist_ok=True)
            for f in d.glob("C*.json"):
                shutil.copy2(f, out / f.name)


def cmd_report():
    from src.eval import metrics as M
    y = labels()
    full, nochal, single = _load("full"), _load("nochallenge"), _load("single")
    out = {"sample_size": len(sample_ids()), "completed": {"full": len(full), "nochallenge": len(nochal), "single": len(single)}}
    clf = json.loads((RESULTS / "classifier.json").read_text())
    done = sorted(full)
    clf_rows = [{"claim_id": c, "label": y[c], "escalated": False,
                 "decision": "investigate" if clf["scores"][c] >= clf["threshold"] else "approve"} for c in done]
    out["decisions"] = {
        "classifier_alone_full_test": clf["test_full"],
        "classifier_alone_same_claims": M.decision_metrics(clf_rows),
        "single_prompt": M.decision_metrics([{"claim_id": c, "label": y[c], "escalated": False,
                                              "decision": single[c]["decision"]} for c in done if c in single]),
        "multi_agent_full": M.decision_metrics(_system_rows(full, y)),
        "multi_agent_no_challenge": M.decision_metrics(_system_rows({c: nochal[c] for c in done if c in nochal}, y)),
    }
    v2 = _load("test_v2")
    if v2:   # post-hoc version 2 (see PROJECT_SPEC "Version 2"); one run on the same test claims
        out["decisions"]["multi_agent_v2"] = M.decision_metrics(_system_rows({c: v2[c] for c in done if c in v2}, y))
        v2_traces = [v2[c] for c in done if c in v2]
        out["v2"] = {"tool_choice": M.tool_choice_metrics(v2_traces, _facts(v2_traces)),
                     "collaboration": M.collaboration_metrics(v2_traces),
                     "reliability": M.reliability_metrics(v2_traces),
                     "llm_calls_mean": round(np.mean([t["totals"]["llm_calls"] for t in v2_traces]), 1),
                     "tokens_billed_total": sum(t["totals"]["tokens"] for t in v2_traces),
                     "note": "billed tokens are lower than a fresh run: unchanged agent calls (Intake, Damage, "
                             "most Policy) were served from the v1 cache; compare LLM calls instead"}
        for split, tags in (("val", "val_v1_vs_val_v2"), ("test", "full_vs_test_v2")):
            f = RESULTS / f"compare_{split}_{tags}.json"
            if f.exists():
                out["v2"][f"compare_{split}"] = json.loads(f.read_text())
    traces = list(full.values())
    out["tool_choice"] = M.tool_choice_metrics(traces, _facts(traces))
    out["collaboration"] = M.collaboration_metrics(traces, nochal)
    out["reliability"] = M.reliability_metrics(traces)
    single_kinds = [M.failure_kind(s["error"]) or "model" for s in single.values() if not s["valid"]]
    out["reliability"]["single_prompt"] = {
        "calls": len(single), "invalid": len(single_kinds),
        "server_failures": single_kinds.count("server"), "model_failures": single_kinds.count("model"),
        "note": "server failures (Gemini 504 timeout / 429 spend cap) were not re-run; "
                "those claims are left out of the single-prompt decision metrics"}
    repeats = {}
    for cid in sample_ids(consistency_only=True):
        runs = [full.get(cid)] + [_load(f"consistency_r{k}").get(cid) for k in (1, 2, 3)]
        runs = [r for r in runs if r]
        if len(runs) > 1:
            repeats[cid] = runs
    out["consistency"] = M.consistency_metrics(repeats) if repeats else "not run yet"
    out["efficiency"] = {"multi_agent_full": M.efficiency_metrics(traces),
                         "single_prompt": {"tokens_mean": round(np.mean([s["tokens"] for s in single.values()]))
                                           if single else None}}
    from src.eval.agent_metrics import agent_quality   # reliability, fraud agent alone, explanation accuracy
    out["agent_quality"] = {"v1": agent_quality(traces, y)}
    if v2:
        out["agent_quality"]["v2"] = agent_quality([v2[c] for c in done if c in v2], y)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(out, indent=1, default=str))
    sheet = _scoring_sheet(full) if full else None
    _per_claim_table(full, nochal, single, clf, y, v2)
    _export_traces()
    _copy_examples(full, v2)

    print(f"completed: {out['completed']}  (sample {out['sample_size']})")
    print(f"\n{'system':34s} {'n':>3} {'agree':>6} {'prec':>5} {'recall':>6} {'F1':>5} {'FPR':>5} {'FNR':>5} {'escal':>5}")
    for name, m in out["decisions"].items():
        s = m["strict_escalated_excluded"]
        print(f"{name:34s} {s['n']:>3} {s['agreement']!s:>6} {s['precision']:>5} {s['recall']:>6} {s['f1']:>5} "
              f"{s['false_positive_rate']:>5} {s['false_negative_rate']:>5} {m['escalation_rate']:>5}")
    print("\nfull metrics -> results/metrics.json" + (f"; scoring sheet -> {sheet}" if sheet else ""))


def cmd_compare(split, tags):
    """Side-by-side decision metrics for finished runs on the same claims (e.g. v1 vs v2)."""
    from src.eval import metrics as M
    y = labels(split)
    runs = {t: _load(t) for t in tags}
    common = sorted(set.intersection(*(set(r) for r in runs.values())))
    print(f"split={split}, {len(common)} claims in all runs ({sum(y[c] for c in common)} fraud)\n")
    print(f"{'run':16s} {'agree':>6} {'prec':>5} {'recall':>6} {'F1':>5} {'FPR':>5} {'escal':>5} {'tokens/claim':>12}  decisions")
    out = {}
    for t, r in runs.items():
        m = M.decision_metrics(_system_rows({c: r[c] for c in common}, y))
        s = m["strict_escalated_excluded"]
        tok = round(np.mean([r[c]["totals"]["tokens"] for c in common]))
        print(f"{t:16s} {s['agreement']!s:>6} {s['precision']:>5} {s['recall']:>6} {s['f1']:>5} "
              f"{s['false_positive_rate']:>5} {m['escalation_rate']:>5} {tok:>12}  {m['decisions']}")
        out[t] = {**m, "tokens_mean_billed": tok}
    changed = [(c, *[(runs[t][c]["final_decision"] or runs[t][c]["outcome"]) for t in tags], y[c]) for c in common
               if len({runs[t][c]["final_decision"] or runs[t][c]["outcome"] for t in tags}) > 1]
    print(f"\n{len(changed)} claims changed decision:")
    for row in changed:
        print("  " + " | ".join(map(str, row[:-1])) + f" | label={'fraud' if row[-1] else 'honest'}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"compare_{split}_{'_vs_'.join(tags)}.json").write_text(json.dumps(out, indent=1, default=str))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["sample", "classifier", "single", "system", "consistency", "report", "compare"])
    p.add_argument("--split", default="test", choices=["test", "val"])
    p.add_argument("--version", default="v2", choices=["v1", "v2"])
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--tags", nargs="+", default=["full"])
    p.add_argument("--tag", default="full")
    p.add_argument("--cap", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--repeats", type=int, default=2)
    a = p.parse_args(argv)
    if a.cmd == "sample":
        cmd_sample(a.n, 10 if a.split == "test" else 0, a.split)
    elif a.cmd == "classifier":
        cmd_classifier()
    elif a.cmd == "single":
        cmd_single(a.limit, a.workers, a.max_tokens)
    elif a.cmd == "system":
        cmd_system(a.tag, a.cap, a.limit, a.workers, a.max_tokens, a.split, a.version)
    elif a.cmd == "consistency":
        cmd_consistency(a.repeats, a.workers, a.max_tokens)
    elif a.cmd == "compare":
        cmd_compare(a.split, a.tags)
    else:
        cmd_report()


if __name__ == "__main__":
    main(sys.argv[1:])
