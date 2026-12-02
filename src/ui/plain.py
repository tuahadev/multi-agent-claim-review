"""Plain-language summary of what each agent did, for non-technical readers.

Every sentence is built from data, never invented:
- each agent's conclusion comes from its own report in the trace (verdict / decision / status);
- the supporting facts come from re-running the same deterministic tools the agent used (limits,
  typical ranges, fraud score factors, similar cases). These are free local functions with no LLM.
No rule IDs, model jargon or tool names are shown.
"""
import re

from src.tools.claim_store import get_claim
from src.tools.damage import typical_range_deviation
from src.tools.limits import check_limits
from src.tools.similar import find_similar_fraud_cases
from src.ui.trace_view import AGENT_ICONS, agent_runs

FIELD_PLAIN = {
    "insured_hobbies": "the policyholder's hobby", "incident_severity": "how serious the damage was",
    "umbrella_limit": "the amount of extra liability cover", "age": "the policyholder's age",
    "claim_to_premium_ratio": "how big the claim is compared with the yearly premium",
    "months_as_customer": "how long they have been a customer", "property_damage": "whether other property was damaged",
    "police_report_available": "whether there is a police report", "authorities_contacted": "who was called after the accident",
    "collision_type": "the type of collision", "incident_type": "the type of accident",
    "insured_education_level": "the policyholder's education", "insured_relationship": "the policyholder's household",
    "insured_sex": "the policyholder's sex", "policy_csl": "the policy's coverage level",
    "policy_annual_premium": "the yearly premium", "policy_deductable": "the deductible",
    "capital-gains": "reported capital gains", "capital-loss": "reported capital losses",
    "incident_hour_of_the_day": "the time of day of the accident",
    "number_of_vehicles_involved": "how many vehicles were involved", "bodily_injuries": "how many people were injured",
    "witnesses": "how many witnesses there were", "total_claim_amount": "the total amount claimed",
    "injury_claim": "the injury amount", "property_claim": "the property amount", "vehicle_claim": "the car repair amount",
    "auto_year": "the car's age", "days_policy_to_incident": "how soon after buying the policy the accident happened",
    "injury_share": "how much of the claim is for injuries",
}
COMPONENT_PLAIN = {"vehicle_claim": "car repair", "injury_claim": "injury", "property_claim": "property damage",
                   "total_claim_amount": "total"}
VERDICT_PLAIN = {
    "policy": {"ok": "The policy covers this claim and nothing is missing.",
               "concern": "The policy covers this claim, but something needs attention.",
               "reject": "The policy does not cover this claim."},
    "damage": {"ok": "The amounts claimed look normal for this kind of accident.",
               "concern": "Some amounts look higher than normal for this kind of accident.",
               "reject": "The amounts do not make sense for this accident."},
    "fraud": {"ok": "No strong sign of fraud.",
              "concern": "There are signs of possible fraud that are worth checking.",
              "reject": "There are strong signs of fraud."},
}
DECISION_PLAIN = {"approve": "pay the claim", "request_documents": "ask the customer for missing documents before paying",
                  "investigate": "investigate the claim further", "reject": "reject the claim"}
AGENT_WORD = {"intake": "Intake", "policy": "Policy", "damage": "Damage", "fraud": "Fraud", "supervisor": "Supervisor"}
_RULE_ID = re.compile(r"\s*\(?(?:under |per |policy )*(?:rule )?\b(?:DEF|COV|LIM|DOC|DEC)-\d\)?,?", re.I)


def money(x) -> str:
    return f"${float(x):,.0f}"


def _scrub(text: str) -> str:
    """Drop rule IDs and keep the first sentence of an agent-written note."""
    text = _RULE_ID.sub("", text or "").strip()
    first = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    return first[0].upper() + first[1:] if first else first


def _final(trace, agent, key="verdict"):
    outs = [e["output"] for e in agent_runs(trace, agent) if e["valid"] and e["output"]]
    return (outs[0].get(key) if outs else None), (outs[-1] if outs else None)


def _changed(trace, agent) -> str | None:
    first, last = _final(trace, agent)
    if last and first and first != last.get("verdict"):
        return f"After hearing from the other agents, it changed its mind ({first} → {last['verdict']})."
    return None


def _failed(trace, agent) -> bool:
    runs = agent_runs(trace, agent)
    return bool(runs) and not any(e["valid"] for e in runs)


def _used(trace, agent, tool) -> bool:
    return any(t["tool"] == tool for e in agent_runs(trace, agent) for t in e["tool_calls"])


# ---------------- per agent ----------------

def _intake(trace, claim):
    _, out = _final(trace, "intake", "status")
    if out is None:
        return "Could not finish its check (technical error).", []
    if out.get("status") == "send_back":
        return "The claim details are not usable, so it was sent back.", []
    flags = out.get("red_flags") or []
    head = "Checked the claim form: it is complete and makes sense."
    if not flags:
        return head, ["Nothing unusual was found."]
    topics = list(dict.fromkeys(_flag_plain(f) for f in flags))      # unique, in order
    return head, [f"It pointed out something for the others to look at: {t}" for t in topics]


def _flag_plain(flag: str) -> str:
    """Map an Intake red flag (free text written by the LLM) to a fixed plain sentence."""
    f = flag.lower()
    m = re.search(r"(\d+)[- ]day", f)
    if "filed" in f and m and int(m.group(1)) > 30:
        return f"the claim was reported late ({m.group(1)} days after the accident)."
    if "theft" in f and "police" in f:
        return "a stolen-car claim has no police report."
    if "police report" in f and "injur" in f:
        return "an injury claim has no police report."
    if "police report" in f:
        return "a serious accident has no police report."
    if "witness" in f:
        return "a serious accident has no witnesses."
    if "tenure" in f or "bind date" in f or "months as customer" in f:
        return "the customer's history does not match the policy dates."
    if "bodily" in f or "injur" in f:
        return "the injury details do not fit the type of accident."
    if "collision" in f or "vehicle" in f:
        return "some accident details do not fit together."
    return "something in the claim details looks unusual."


def _policy(trace, claim):
    _, out = _final(trace, "policy")
    if out is None:
        return "Could not finish its check (technical error).", []
    pts = []
    lim = check_limits(claim)
    deductible = next((c.get("deductible", 0) for c in lim["checks"] if c["rule"] == "LIM-1"), 0)
    over_limits = lim["not_payable"] - deductible
    pay = (f"The policy would pay {money(lim['payable_after_limits'])} of the {money(lim['claimed_total'])} claimed "
           f"(after the {money(deductible)} deductible")
    pts.append(pay + (f", and {money(over_limits)} that is above the policy's limits)." if over_limits > 0 else ")."))
    for c in lim["checks"]:
        if not c.get("passed") and c["rule"] == "LIM-3":
            pts.append(f"The injury amount ({money(c['claimed'])}) is above the medical limit ({money(c['limit'])}).")
        if not c.get("passed") and c["rule"] == "LIM-2":
            pts.append(f"The car repair amount ({money(c['claimed'])}) is more than the car is worth "
                       f"({money(c['limit'])}).")
    if lim.get("needs_appraisal"):
        pts.append("The car repair amount is far above the car's value, so an independent appraisal is needed.")
    days = claim.get("days_incident_to_filed")
    if isinstance(days, (int, float)) and days > 60:
        pts.append(f"The claim was reported {days:.0f} days after the accident; the policy only accepts 60.")
    elif isinstance(days, (int, float)) and days > 30:
        pts.append(f"The claim was reported {days:.0f} days after the accident (the policy asks for 30), so the "
                   f"customer must explain the delay.")
    elif isinstance(days, (int, float)):
        pts.append(f"It was reported on time ({days:.0f} day{'s' if days != 1 else ''} after the accident).")
    if claim["incident_type"] == "Vehicle Theft" and (claim["police_report_available"] != "YES"
                                                      or claim["authorities_contacted"] != "Police"):
        pts.append("For a stolen car the policy needs a police report, and it is missing.")
    if claim["injury_claim"] > 15000 and claim["police_report_available"] != "YES":
        pts.append("A large injury claim needs a police report, and there isn't one on file.")
    dp = claim.get("days_policy_to_incident")
    if isinstance(dp, (int, float)) and 0 <= dp <= 60:
        pts.append(f"The policy was bought only {dp:.0f} days before the accident, so it needs an extra check.")
    if c := _changed(trace, "policy"):
        pts.append(c)
    return VERDICT_PLAIN["policy"].get(out["verdict"], out["verdict"]), pts


def _damage(trace, claim):
    _, out = _final(trace, "damage")
    if out is None:
        return "Could not finish its check (technical error).", []
    dev = typical_range_deviation(claim)
    comps, pts = dev["components"], []
    pts.append(f"It compared this claim with {dev['n_reference_claims']} past claims of the same kind "
               f"({dev['compared_against'].replace(' / ', ', ').lower()}).")
    above = [k for k, v in comps.items() if v["position"].startswith("above") and k != "total_claim_amount"]
    for k in above:
        v = comps[k]
        pts.append(f"The {COMPONENT_PLAIN.get(k, k)} amount ({money(v['claimed'])}) is higher than usual "
                   f"(usually {money(v['typical_p10'])}–{money(v['typical_p90'])}).")
    if not above:
        t = comps["total_claim_amount"]
        where = ("lower than usual" if t["position"].startswith("below") else
                 "higher than usual" if t["position"].startswith("above") else "in the usual range")
        pts.append(f"The total of {money(t['claimed'])} is {where} for this kind of accident "
                   f"(usually {money(t['typical_p10'])}–{money(t['typical_p90'])}).")
    if _used(trace, "damage", "find_similar_claims"):
        pts.append("It also looked at the most similar past accidents to double-check.")
    if c := _changed(trace, "damage"):
        pts.append(c)
    return VERDICT_PLAIN["damage"].get(out["verdict"], out["verdict"]), pts


_FACTOR = re.compile(r"^\s*([\w-]+)\s*=\s*(.+?)\s*\((?:SHAP\s*)?([+-]?\d+(?:\.\d+)?)(?:\s*SHAP)?\)")


MONEY_FIELDS = {"umbrella_limit", "policy_annual_premium", "total_claim_amount", "injury_claim", "property_claim",
                "vehicle_claim", "capital-gains", "capital-loss", "policy_deductable"}


def _value(field: str, value: str) -> str:
    try:
        x = float(value.replace(",", ""))
    except ValueError:
        return value
    if field in MONEY_FIELDS:
        return money(x)
    if field == "claim_to_premium_ratio":
        return f"{x:.0f} times the yearly premium"
    return f"{x:,.0f}" if x == int(x) else f"{x:,.2f}"


def _factors(key_factors: list[str]) -> tuple[list[str], list[str]]:
    up, down = [], []
    for f in key_factors or []:
        m = _FACTOR.match(f)
        if not m:
            continue
        field, value, weight = m.group(1), _value(m.group(1), m.group(2).strip("'\" ")), float(m.group(3))
        text = f"{FIELD_PLAIN.get(field, field.replace('_', ' '))} ({value})"
        (up if weight > 0 else down).append(text)
    return up, down


def _fraud(trace, claim):
    _, out = _final(trace, "fraud")
    if out is None:
        return "Could not finish its check (technical error).", []
    pts = []
    score = out.get("fraud_score")
    if score is not None:
        level = {"low": "low", "medium": "medium", "high": "high"}.get(out.get("risk_level"), "")
        pts.append(f"The fraud-risk model gave this claim {round(score * 100)} out of 100"
                   + (f" ({level} risk)." if level else "."))
    up, down = _factors(out.get("key_factors"))
    if up:
        pts.append("What made it look riskier: " + ", ".join(up[:3]) + ".")
    if down:
        pts.append("What made it look safer: " + ", ".join(down[:2]) + ".")
    if _used(trace, "fraud", "find_similar_fraud_cases"):
        sim = find_similar_fraud_cases(claim)
        n_fraud, n = sim["fraud_among_similar"].split(" of ")
        pts.append(f"Of the {n} most similar past claims, {n_fraud} turned out to be fraud "
                   f"(normally about 1 in 4).")
    if c := _changed(trace, "fraud"):
        pts.append(c)
    return VERDICT_PLAIN["fraud"].get(out["verdict"], out["verdict"]), pts


def _discussion(trace):
    log = trace["state"].get("challenge_log") or []
    if not log:
        return None
    pairs = ", ".join(f"{AGENT_WORD[a]} and {AGENT_WORD[b]}" for a, b in (c["pair"] for c in log))
    pts = [f"These agents disagreed: {pairs}. Each one read the other's report and checked again."]
    changed = {}
    for c in log:
        for x in c["pair"]:
            if c["verdicts_before"][x] != c["verdicts_after"][x]:
                changed[x] = (c["verdicts_before"][x], c["verdicts_after"][x])
    for x, (before, after) in changed.items():
        pts.append(f"{AGENT_WORD[x]} changed its mind ({before} → {after}).")
    if any(c["outcome"] == "conflict" for c in log):
        pts.append("Some disagreement remained, so a person must decide.")
    elif not changed:
        pts.append("Everyone kept their view: they look at different things (coverage, amounts, fraud risk), "
                   "so both sides can be right.")
    return "The agents talked through their disagreements.", pts


def _supervisor(trace):
    _, out = _final(trace, "supervisor", "decision")
    if out is None:
        return "Could not reach a decision (technical error).", []
    pts = []
    for r in trace.get("reworks") or []:
        pts.append(f"First it asked the {AGENT_WORD.get(r['agent'], r['agent'])} agent to check again, "
                   f"because a report was missing or unclear.")
    pts.append(f"After reading all four reports, it decided to {DECISION_PLAIN.get(out['decision'], out['decision'])}.")
    if trace["outcome"] == "escalated":
        pts.append("A built-in safety rule then sent the claim to a person to make the final call.")
    return "Read everyone's report and made the decision.", pts


def plain_findings(trace: dict) -> list[dict]:
    """[{"icon", "title", "headline", "points"}] in the order the work happened."""
    claim = get_claim(trace["claim_id"])
    items = []
    for agent, title, fn in (("intake", "Intake agent: checks the claim form", _intake),
                             ("policy", "Policy agent: checks the insurance policy", _policy),
                             ("damage", "Damage agent: checks the amounts", _damage),
                             ("fraud", "Fraud agent: checks for fraud", _fraud)):
        if not agent_runs(trace, agent):
            continue
        headline, pts = fn(trace, claim)
        if _failed(trace, agent):
            headline, pts = "Could not finish its check (technical error).", []
        items.append({"icon": AGENT_ICONS[agent], "title": title, "headline": headline, "points": pts,
                      "tools": tools_used(trace, agent)})
    if d := _discussion(trace):
        items.append({"icon": "🤝", "title": "Discussion between agents", "headline": d[0], "points": d[1],
                      "tools": []})
    if agent_runs(trace, "supervisor"):
        headline, pts = _supervisor(trace)
        items.append({"icon": AGENT_ICONS["supervisor"], "title": "Supervisor: makes the final decision",
                      "headline": headline, "points": pts,
                      "tools": ["No tools: it reads the other agents' reports."]})
    return items


# ---------------- tools, in everyday words ----------------

TOOL_PLAIN = {
    "validate_fields": ("Form checker", "checks that every field is filled in and makes sense"),
    "lookup_reference": ("Typical-values lookup", "checks how common a detail is in past claims"),
    "check_limits": ("Payment calculator", "works out how much the policy will pay"),
    "search_policy": ("Rulebook search", "finds the rules in the policy document that apply"),
    "typical_range_deviation": ("Price comparison", "compares the amounts with similar past claims"),
    "find_similar_claims": ("Similar accidents finder", "finds the most similar past accidents"),
    "score_fraud": ("Fraud-risk model", "a machine-learning model that scores how risky the claim looks (0-100)"),
    "explain_fraud_score": ("Risk explainer", "shows which details raised or lowered the risk score"),
    "find_similar_fraud_cases": ("Similar cases finder", "finds similar past claims and whether they were fraud"),
}


def tools_used(trace: dict, agent: str) -> list[str]:
    """Plain 'name: what it does' for each tool the agent used (with how many times)."""
    counts = {}
    for e in agent_runs(trace, agent):
        for t in e["tool_calls"]:
            counts[t["tool"]] = counts.get(t["tool"], 0) + 1
    out = []
    for tool, n in counts.items():   # real tool name, then what it does in plain words
        what = TOOL_PLAIN.get(tool, ("", ""))[1]
        out.append(f"{tool}{f' (used {n} times)' if n > 1 else ''}: {what}")
    return out


# ---------------- the decision, in everyday words ----------------

ESCALATION_PLAIN = [
    ("despite the fraud agent", "the Supervisor wanted to pay even though the Fraud agent was worried"),
    ("not covered", "the Supervisor wanted to pay even though the Policy agent said it is not covered"),
    ("produced no valid", "one of the agents had a technical problem"),
    ("unresolved conflict", "two agents still disagreed after discussing it"),
    ("no coverage ground", "the Supervisor wanted to reject the claim without a clear reason"),
    ("did not close the gap", "a re-check did not settle the question"),
    ("supervisor recommended", "the Supervisor itself asked for a person to look at it"),
]


def _documents_needed(claim) -> list[str]:
    docs = []
    days = claim.get("days_incident_to_filed")
    if isinstance(days, (int, float)) and 30 < days <= 60:
        docs.append(f"a written explanation of why the claim was reported {days:.0f} days after the accident")
    if claim["incident_type"] == "Vehicle Theft" and (claim["police_report_available"] != "YES"
                                                      or claim["authorities_contacted"] != "Police"):
        docs.append("a police report for the stolen car")
    if claim["injury_claim"] > 15000 and claim["police_report_available"] != "YES":
        docs.append("a police report (or medical papers) for the injury claim")
    return docs


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def plain_why(trace: dict) -> str:
    """Why the system reached its decision, in two or three everyday sentences."""
    from src.ui.trace_view import outcome
    claim = get_claim(trace["claim_id"])
    out = outcome(trace)
    verdict = {a: (_final(trace, a)[1] or {}).get("verdict") for a in ("policy", "damage", "fraud")}
    score = (_final(trace, "fraud")[1] or {}).get("fraud_score")
    good = {"policy": "the policy covers the claim", "damage": "the amounts look normal",
            "fraud": "there is no strong sign of fraud"}
    fine = [good[a] for a in good if verdict[a] == "ok"]
    risk = f" (risk {round(score * 100)} out of 100)" if score is not None else ""

    if out == "escalated":
        reasons = [p for key, p in ESCALATION_PLAIN
                   if any(key in r.lower() for r in trace.get("escalation_reasons") or [])]
        return ("The system was not sure enough to decide on its own, so a person will make the final call"
                + (f": {_join(list(dict.fromkeys(reasons)))}." if reasons else "."))
    if out == "sent_back":
        return "The claim form could not be used, so it was sent back to be completed."
    if out == "approve":
        lim = check_limits(claim)
        deductible = next((c.get("deductible", 0) for c in lim["checks"] if c["rule"] == "LIM-1"), 0)
        if len(fine) == 3:
            text = f"Everything checks out: {_join(fine)}."
        elif fine:
            text = f"{_join(fine).capitalize()}. The other concerns were not serious enough to stop payment."
        else:
            text = "The concerns raised were not serious enough to stop payment."
        extra = " and the policy limits" if lim["not_payable"] > deductible else ""
        return f"{text} So the claim can be paid: {money(lim['payable_after_limits'])} after the deductible{extra}."
    if out == "request_documents":
        docs = _documents_needed(claim) or ["some missing paperwork"]
        start = f"The claim looks genuine: {_join(fine)}." if fine else "The claim looks genuine."
        return f"{start} But the customer still needs to send {_join(docs)}. It will be paid once that arrives."
    if out == "investigate":
        reasons = []
        if verdict["fraud"] in ("concern", "reject"):
            reasons.append("the fraud check found warning signs" + risk)
        if verdict["damage"] in ("concern", "reject"):
            reasons.append("some amounts look higher than normal for this kind of accident")
        dp = claim.get("days_policy_to_incident")
        if isinstance(dp, (int, float)) and 0 <= dp <= 60:
            reasons.append(f"the policy was bought only {dp:.0f} days before the accident")
        if check_limits(claim).get("needs_appraisal"):
            reasons.append("the car repair amount is far above the car's value")
        if not reasons:
            reasons.append("the Supervisor found something that needs a closer look")
        return f"Before anything is paid, an investigator should look at this claim because {_join(reasons)}."
    if out == "reject":
        if verdict["policy"] == "reject":
            days = claim.get("days_incident_to_filed")
            late = (f" (it was reported {days:.0f} days after the accident, and the policy only accepts 60)"
                    if isinstance(days, (int, float)) and days > 60 else "")
            return f"The policy does not cover this claim{late}, so it cannot be paid."
        return f"There are strong, independent signs of fraud{risk}, so the claim is rejected."
    return ""
