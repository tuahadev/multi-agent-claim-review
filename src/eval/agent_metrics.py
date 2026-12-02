"""Three agent-level metrics shown on the app's Results page (computed by `evaluate report`):

1. reliability: broken agent reports and failed tool calls across all agent runs;
2. fraud agent alone: how good the Fraud agent's own verdict is as a fraud flag;
3. explanation accuracy: do the dollar amounts and scores in the Supervisor's explanation trace back
   to the claim record, the tool results or the policy limits (hallucinated numbers check).
"""
import json
import re
from itertools import combinations

from src.eval.metrics import failure_kind
from src.paths import POLICY



def reliability(traces: list[dict]) -> dict:
    runs = [e for t in traces for e in t["events"] if e["type"] == "agent_run"]
    calls = [c for e in runs for c in e["tool_calls"]]
    broken = sum(not e["valid"] and failure_kind(e["error"]) == "model" for e in runs)
    return {"agent_runs": len(runs), "broken_reports": broken,
            "infra_failures": sum(not e["valid"] for e in runs) - broken,
            "tool_calls": len(calls), "failed_tool_calls": sum(not c["ok"] for c in calls)}


def fraud_agent_alone(traces: list[dict], labels: dict[str, int]) -> dict:
    """The Fraud agent's final verdict as a fraud flag (concern/reject = flag)."""
    tp = fp = fn = tn = 0
    for t in traces:
        v = ((t["state"]["reports"].get("fraud")) or {}).get("verdict")
        if v is None:
            continue
        flag, y = v in ("concern", "reject"), labels[t["claim_id"]]
        tp += flag and y; fp += flag and not y; fn += (not flag) and y; tn += (not flag) and not y
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"claims": tp + fp + fn + tn, "precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0,
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


# ---------------- explanation accuracy ----------------

def _numbers_in(obj) -> list[float]:
    out = []
    if isinstance(obj, dict):
        for v in obj.values():
            out += _numbers_in(v)
    elif isinstance(obj, list):
        for v in obj:
            out += _numbers_in(v)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        out.append(float(obj))
    return out


CLAIM_AMOUNTS = ("total_claim_amount", "vehicle_claim", "injury_claim", "property_claim")


def known_numbers(claim_id: str) -> dict[str, set[float]]:
    """Numbers the Supervisor may legitimately quote, by kind:
    money:   claim record + tool results + policy limits, and claimed amount +/- a reference value
             (e.g. "$13,290 above the car's value"), sums of claimed amounts, 125% of a value (appraisal line);
    percent: deviations reported by the tools, and claimed amount vs a reference value ("31.6% above"),
             plus fraud score x 100;
    plain:   every raw number (scores like 0.932, ratios like 59.18)."""
    from src.tools.claim_store import get_claim
    from src.tools.registry import execute_tool
    claim = get_claim(claim_id)
    results = {t: execute_tool(t, {"claim_id": claim_id}).get("result") for t in
               ("check_limits", "typical_range_deviation", "find_similar_claims", "score_fraud", "explain_fraud_score")}
    limits = json.loads((POLICY / "limits.json").read_text())
    plain = {round(x, 6) for x in _numbers_in(claim) + _numbers_in(results) + _numbers_in(limits) if x == x}
    refs = {x for x in _numbers_in(results) + _numbers_in(limits) if abs(x) >= 100}
    claimed = {float(claim[k]) for k in CLAIM_AMOUNTS} | {float(x) for x in _numbers_in(results["check_limits"])
                                                          if abs(x) >= 100}
    money = {x for x in plain if abs(x) >= 100}
    money |= {round(a + b, 2) for a, b in combinations(sorted(claimed), 2)}
    money |= {round(abs(a - r), 2) for a in claimed for r in refs}
    money |= {round(x * 1.25, 2) for x in money | refs}
    percent = {round((a / r - 1) * 100, 6) for a in claimed for r in refs if r} |               {round((r / a - 1) * 100, 6) for a in claimed for r in refs if a}
    percent |= {x for x in plain if abs(x) <= 1000}                     # deviation % reported by the tools
    percent |= {round(x * 100, 6) for x in plain if 0 <= x <= 1}         # scores and rates as %
    return {"money": money, "percent": percent, "plain": plain}


def _decimals(text: str) -> int:
    return len(text.split(".")[1]) if "." in text else 0


def _matches(x: float, d: int, pool: set[float], whole_dollar: bool = False) -> bool:
    """Equal once the known value is rounded (or cut off) to the precision the explanation wrote."""
    if whole_dollar:
        return any(abs(k - x) <= 0.5 for k in pool)
    scale = 10 ** d
    return any(abs(round(k, d) - x) < 1e-9 or abs(int(k * scale) / scale - x) < 1e-9 for k in pool)


def _grounded(x: float, kind: str, d: int, known: dict[str, set[float]]) -> bool:
    if kind == "money":
        return _matches(x, d, known["money"], whole_dollar=(d == 0)) or _matches(x, d, known["money"])
    if kind == "percent":
        return _matches(x, d, known["percent"])
    return _matches(x, d, known["plain"])


_TYPED = re.compile(r"(\$\s?)?([\d,]*\d(?:\.\d+)?)(\s?%)?")


def explanation_numbers(text: str) -> list[tuple[float, str, int]]:
    """(value, kind, decimals) for each dollar amount, percentage or decimal number in the text.
    Plain whole numbers (counts, years, days) are skipped: they carry little hallucination risk."""
    out = []
    for m in _TYPED.finditer(text or ""):
        dollar, num, pct = m.group(1), m.group(2), m.group(3)
        if m.start() > 0 and (text[m.start() - 1].isalnum() or text[m.start() - 1] in "-/"):
            continue                                                     # part of a rule ID or a date
        kind = "money" if dollar else "percent" if pct else "plain"
        if kind == "plain" and "." not in num:
            continue
        out.append((float(num.replace(",", "")), kind, _decimals(num)))
    return out


def explanation_accuracy(traces: list[dict], known_for=known_numbers) -> dict:
    per_claim, total, ok = {}, 0, 0
    for t in traces:
        expl = ((t["state"].get("supervisor")) or {}).get("explanation")
        nums = explanation_numbers(expl)
        if not nums:
            continue
        known = known_for(t["claim_id"])
        bad = [x for x, kind, d in nums if not _grounded(x, kind, d, known)]
        per_claim[t["claim_id"]] = {"numbers": len(nums), "ungrounded": bad}
        total += len(nums); ok += len(nums) - len(bad)
    clean = sum(not v["ungrounded"] for v in per_claim.values())
    return {"explanations_checked": len(per_claim), "numbers_checked": total,
            "numbers_grounded_rate": round(ok / total, 3) if total else None,
            "explanations_fully_grounded": clean,
            "fully_grounded_rate": round(clean / len(per_claim), 3) if per_claim else None,
            "ungrounded_examples": {c: v["ungrounded"] for c, v in per_claim.items() if v["ungrounded"]}}


def agent_quality(traces: list[dict], labels: dict[str, int]) -> dict:
    return {"reliability": reliability(traces), "fraud_agent_alone": fraud_agent_alone(traces, labels),
            "explanation_accuracy": explanation_accuracy(traces)}
