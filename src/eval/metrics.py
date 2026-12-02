"""Evaluation metrics (spec §8): pure functions over decision rows and trace files.

Decision → fraud-flag mapping: reject / investigate → flag (Y); approve / request_documents → no flag (N).
(request_documents, v2 only: a legitimate claim waiting for paperwork, not a fraud suspicion.)
Escalated claims are excluded from the "strict" agreement metrics and reported separately;
a second variant counts escalation as a flag (a human will look at it either way).
"""
from collections import Counter
from statistics import mean, median

FLAG = {"approve": 0, "request_documents": 0, "investigate": 1, "reject": 1}   # v2 adds request_documents
USD_PER_M_TOKENS = 0.82   # observed from the user's billing: $0.35 / ~428k tokens (2026-11-28)


def _confusion(pairs):
    tp = sum(1 for y, p in pairs if y == 1 and p == 1)
    fp = sum(1 for y, p in pairs if y == 0 and p == 1)
    fn = sum(1 for y, p in pairs if y == 1 and p == 0)
    tn = sum(1 for y, p in pairs if y == 0 and p == 0)
    return tp, fp, fn, tn


def _rates(pairs) -> dict:
    tp, fp, fn, tn = _confusion(pairs)
    n = len(pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": n,
        "agreement": round((tp + tn) / n, 3) if n else None,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0,
        "false_positive_rate": round(fp / (fp + tn), 3) if fp + tn else 0.0,
        "false_negative_rate": round(fn / (fn + tp), 3) if fn + tp else 0.0,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def decision_metrics(rows: list[dict]) -> dict:
    """rows: {"label": 0/1, "decision": approve|investigate|reject|None, "escalated": bool}."""
    decided = [(r["label"], FLAG[r["decision"]]) for r in rows if not r.get("escalated") and r["decision"]]
    escalated = [r for r in rows if r.get("escalated")]
    as_flag = [(r["label"], 1 if r.get("escalated") else FLAG[r["decision"]]) for r in rows
               if r.get("escalated") or r["decision"]]
    return {
        "n_claims": len(rows),
        "decisions": dict(Counter("escalated" if r.get("escalated") else r["decision"] for r in rows)),
        "escalation_rate": round(len(escalated) / len(rows), 3) if rows else 0.0,
        "fraud_rate_overall": round(mean(r["label"] for r in rows), 3) if rows else None,
        "fraud_rate_among_escalated": round(mean(r["label"] for r in escalated), 3) if escalated else None,
        "strict_escalated_excluded": _rates(decided),
        "escalation_counted_as_flag": _rates(as_flag),
    }


# ---------------- trace-based metrics ----------------

def _runs(trace, agent=None, phase=None):
    return [e for e in trace["events"] if e["type"] == "agent_run"
            and (agent is None or e["agent"] == agent) and (phase is None or e["phase"] == phase)]


def _tools(run):
    return [t["tool"] for t in run["tool_calls"]]


def tool_choice_metrics(traces: list[dict], facts: dict[str, dict]) -> dict:
    """facts[claim_id]: {"fraud_band", "any_above_range", "incident_type", "intake_red_flags"}
    computed directly from the tools, so expectations don't depend on what the agents claimed."""
    out = {"fraud": Counter(), "damage": Counter(), "policy_search_by_type": {}, "first_tool_correct": Counter(),
           "intake_lookups": [], "tools_per_run": {}, "failed_tool_calls": 0, "total_tool_calls": 0}
    search_by_type = {}
    per_agent = {}
    for tr in traces:
        f = facts[tr["claim_id"]]
        for run in _runs(tr):
            per_agent.setdefault(run["agent"], []).append(len(run["tool_calls"]))
            out["total_tool_calls"] += len(run["tool_calls"])
            out["failed_tool_calls"] += sum(not t["ok"] for t in run["tool_calls"])
        for agent, first in (("intake", "validate_fields"), ("damage", "typical_range_deviation"), ("fraud", "score_fraud")):
            for run in _runs(tr, agent, "initial"):
                tools = _tools(run)
                out["first_tool_correct"][f"{agent}_ok" if tools[:1] == [first] else f"{agent}_wrong"] += 1

        fraud = _runs(tr, "fraud", "initial")
        if fraud:
            used = set(_tools(fraud[0]))
            flags = bool(f["intake_red_flags"])
            if f["fraud_band"] == "uncertain" or flags:
                required = {"score_fraud", "explain_fraud_score", "find_similar_fraud_cases"}
            elif f["fraud_band"] == "high":
                required = {"score_fraud", "explain_fraud_score"}
            else:
                required = {"score_fraud"}
            out["fraud"]["required_met" if required <= used else "required_missed"] += 1
            out["fraud"]["extra_tools" if used - required else "no_extra"] += 1
            out["fraud"][f"band_{f['fraud_band']}{'_flags' if flags else ''}->{len(used)}_tools"] += 1

        damage = _runs(tr, "damage", "initial")
        if damage:
            called = "find_similar_claims" in _tools(damage[0])
            key = ("above_range" if f["any_above_range"] else "within_range") + ("->lookup" if called else "->no_lookup")
            out["damage"][key] += 1

        policy = _runs(tr, "policy", "initial")
        if policy:
            n_search = _tools(policy[0]).count("search_policy")
            search_by_type.setdefault(f["incident_type"], []).append(n_search)

        intake = _runs(tr, "intake", "initial")
        if intake:
            out["intake_lookups"].append(_tools(intake[0]).count("lookup_reference"))

    out["policy_search_by_type"] = {t: {"claims": len(v), "avg_searches": round(mean(v), 2),
                                        "share_with_search": round(sum(x > 0 for x in v) / len(v), 2)}
                                    for t, v in search_by_type.items()}
    out["tools_per_run"] = {a: round(mean(v), 2) for a, v in per_agent.items()}
    il = out.pop("intake_lookups")
    out["intake_lookups"] = {"avg": round(mean(il), 2) if il else None, "max": max(il) if il else None,
                             "over_limit_of_2": sum(x > 2 for x in il)}
    d = out["damage"]
    decided = sum(d.values())
    out["damage"]["rule_followed_rate"] = round(
        (d["above_range->lookup"] + d["within_range->no_lookup"]) / decided, 3) if decided else None
    out["fraud"] = dict(out["fraud"]); out["damage"] = dict(out["damage"])
    out["first_tool_correct"] = dict(out["first_tool_correct"])
    return out


def collaboration_metrics(traces: list[dict], no_challenge: dict[str, dict] | None = None) -> dict:
    """Challenge rounds and rework. `no_challenge` maps claim_id -> result of the same claim run
    with challenges disabled, to measure whether challenges changed the final outcome."""
    pair_outcomes, verdict_changes = Counter(), 0
    with_challenge = [t for t in traces if t["challenge_rounds"] > 0]
    cap_hit = sum(any("unresolved conflict" in r for r in t["escalation_reasons"]) for t in traces)
    for t in traces:
        for c in t["state"]["challenge_log"] or []:
            pair_outcomes[c["outcome"]] += 1
            verdict_changes += sum(c["verdicts_before"][a] != c["verdicts_after"][a] for a in c["pair"])
    changed = []
    if no_challenge:
        for t in with_challenge:
            other = no_challenge.get(t["claim_id"])
            if other and _outcome(other) != _outcome(t):
                changed.append({"claim_id": t["claim_id"], "with": _outcome(t), "without": _outcome(other)})
    reworks = [r for t in traces for r in t["reworks"]]
    return {
        "claims_with_challenge": len(with_challenge),
        "challenge_rate": round(len(with_challenge) / len(traces), 3) if traces else 0.0,
        "pair_outcomes": dict(pair_outcomes),
        "agent_verdict_changes_in_challenges": verdict_changes,
        "cap_hit_unresolved": cap_hit,
        "final_outcome_changed_by_challenge": changed,
        "claims_with_rework": sum(bool(t["reworks"]) for t in traces),
        "rework_changed_verdict": sum(r["verdict_before"] != r["verdict_after"] for r in reworks),
        "rework_agents": dict(Counter(r["agent"] for r in reworks)),
    }


def _outcome(result: dict) -> str:
    return "escalated" if result["outcome"] == "escalated" else (result["final_decision"] or result["outcome"])


SERVER_MARKERS = ("429", "500", "503", "504", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED", "UNAVAILABLE")
CONNECTION_MARKERS = ("client has been closed", "Timeout", "ConnectError", "ReadError", "WriteError",
                      "RemoteProtocolError", "WinError 10054")


def failure_kind(error: str | None) -> str | None:
    """Classify why an agent run produced no valid output.
    'server': the LLM provider refused or timed out (not the model's fault);
    'connection': our HTTP client failed (a fixed thread-safety bug, or a dropped connection);
    'model': the model answered but its report was invalid. None = no error."""
    if not error:
        return None
    if any(m in error for m in SERVER_MARKERS):
        return "server"
    if any(m in error for m in CONNECTION_MARKERS):
        return "connection"
    return "model"


def has_infra_failure(trace: dict) -> bool:
    """True if any agent run in this trace failed for server/connection reasons."""
    return any(not r["valid"] and failure_kind(r["error"]) in ("server", "connection") for r in _runs(trace))


def reliability_metrics(traces: list[dict]) -> dict:
    runs = [e for t in traces for e in _runs(t)]
    kinds = Counter(failure_kind(r["error"]) or "model" for r in runs if not r["valid"])
    return {
        "agent_runs": len(runs),
        "invalid_agent_outputs": sum(not r["valid"] for r in runs),
        "invalid_rate": round(sum(not r["valid"] for r in runs) / len(runs), 4) if runs else 0.0,
        "failures_by_kind": {"server": kinds["server"], "connection": kinds["connection"], "model": kinds["model"]},
        "model_invalid_rate": round(kinds["model"] / len(runs), 4) if runs else 0.0,
        "claims_with_any_invalid": sum(any(not r["valid"] for r in _runs(t)) for t in traces),
        "errors": dict(Counter(f"{r['agent']}: {(r['error'] or '')[:60]}" for r in runs if not r["valid"])),
    }


def consistency_metrics(repeats: dict[str, list[dict]]) -> dict:
    """repeats[claim_id] = results of the same claim across runs. Reported twice: over all runs,
    and over runs not hit by a server/connection failure (an API failure makes the harness
    escalate, which is not the model changing its mind)."""
    def _stats(reps):
        reps = {c: rs for c, rs in reps.items() if len(rs) > 1}
        same = {cid: len({_outcome(r) for r in rs}) == 1 for cid, rs in reps.items()}
        verdict_agree = Counter()
        for rs in reps.values():
            for agent in ("policy", "damage", "fraud"):
                verdicts = {(r["state"]["reports"].get(agent) or {}).get("verdict") for r in rs}
                verdict_agree[f"{agent}_same" if len(verdicts) == 1 else f"{agent}_differs"] += 1
        return {
            "claims": len(reps),
            "runs_per_claim": sorted({len(v) for v in reps.values()}),
            "identical_final_outcome": sum(same.values()),
            "identical_rate": round(sum(same.values()) / len(reps), 3) if reps else None,
            "per_claim_outcomes": {cid: [_outcome(r) for r in rs] for cid, rs in reps.items()},
            "agent_verdict_stability": dict(verdict_agree),
        }
    clean = {cid: [r for r in rs if not has_infra_failure(r)] for cid, rs in repeats.items()}
    return {**_stats(repeats),
            "runs_with_server_failure": sum(has_infra_failure(r) for rs in repeats.values() for r in rs),
            "excluding_server_failures": _stats(clean)}


def efficiency_metrics(traces: list[dict]) -> dict:
    secs = [t["seconds"] for t in traces]
    tokens = [t["totals"]["tokens"] for t in traces]
    calls = [t["totals"]["llm_calls"] for t in traces]
    return {
        "claims": len(traces),
        "seconds_mean": round(mean(secs), 1) if secs else None,
        "seconds_median": round(median(secs), 1) if secs else None,
        "llm_calls_mean": round(mean(calls), 1) if calls else None,
        "tokens_mean": round(mean(tokens)) if tokens else None,
        "tokens_total_billed": sum(tokens),
        "est_cost_per_claim_usd": round(mean(tokens) * USD_PER_M_TOKENS / 1e6, 4) if tokens else None,
        "note": "tokens = billed (uncached) only; cached calls cost 0",
    }
