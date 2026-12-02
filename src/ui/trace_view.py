"""Pure helpers that turn a claim trace (src/harness/run.py output) into things the UI shows:
a step-by-step story, a flow diagram (Graphviz DOT) of the path the claim took, and timeline
rows. No Streamlit here, so everything is unit-tested.
"""
import json
from pathlib import Path

from src.paths import ROOT

TRACES = ROOT / "results" / "traces"
RUN_SETS = {   # label -> (folder in results/traces, folder in runs/eval)
    "Test claims, version 2 (current system)": ("test_v2", "test_v2"),
    "Test claims, version 1 (Phase 5 system)": ("test_v1", "full"),
    "Validation claims, version 2": ("val_v2", "val_v2"),
    "Validation claims, version 1": ("val_v1", "val_v1"),
}
SPECIALISTS = ("policy", "damage", "fraud")
AGENT_NAMES = {"intake": "Intake", "policy": "Policy", "damage": "Damage", "fraud": "Fraud",
               "supervisor": "Supervisor"}
AGENT_ICONS = {"intake": "🗂️", "policy": "📜", "damage": "🔧", "fraud": "🕵️", "supervisor": "👔"}

# Status colors (fixed status palette), always paired with an icon + word, never color alone.
VERDICT_STYLE = {   # verdict -> (icon, border, fill)
    "ok": ("✓", "#0aac23", "#e4f6e7"),
    "concern": ("!", "#c98a00", "#fff4d6"),
    "reject": ("✗", "#dc3c3d", "#fbe3e3"),
    None: ("·", "#8a8a8a", "#f2f2f2"),
}
DECISION_STYLE = {   # decision -> (icon, border, fill, plain words)
    "approve": ("✓", "#0aac23", "#e4f6e7", "Approve: pay the claim"),
    "request_documents": ("📄", "#257de0", "#e3effc", "Request documents before paying"),
    "investigate": ("!", "#c98a00", "#fff4d6", "Investigate further"),
    "reject": ("✗", "#dc3c3d", "#fbe3e3", "Reject the claim"),
    "escalated": ("👤", "#f18a59", "#fde9df", "Escalated to a human reviewer"),
    "sent_back": ("↩", "#8a8a8a", "#f2f2f2", "Sent back: claim data unusable"),
}
GREY = "#c4c4c4"


# ---------------- loading ----------------

def run_dir(label: str) -> Path | None:
    exported, live = RUN_SETS[label]
    for d in (TRACES / exported, ROOT / "runs" / "eval" / live):
        if d.exists() and any(d.glob("C*.json")):
            return d
    return None


def available_run_sets() -> list[str]:
    return [label for label in RUN_SETS if run_dir(label)]


def list_claims(label: str) -> list[str]:
    d = run_dir(label)
    return sorted(p.stem for p in d.glob("C*.json")) if d else []


def load_trace(label: str, claim_id: str) -> dict:
    return json.loads((run_dir(label) / f"{claim_id}.json").read_text(encoding="utf-8"))


def outcome(trace: dict) -> str:
    return "escalated" if trace["outcome"] == "escalated" else (trace["final_decision"] or trace["outcome"])


# ---------------- step-by-step story ----------------

def _tools_text(run: dict) -> str:
    names = [t["tool"] for t in run["tool_calls"]]
    if not names:
        return "no tools"
    counts = {}
    for n in names:
        counts[n] = counts.get(n, 0) + 1
    return ", ".join(f"{n} ×{c}" if c > 1 else n for n, c in counts.items())


def _route_text(e: dict) -> tuple[str, str]:
    frm, to, why = e["from"], e["to"], "; ".join(e["reasons"])
    if frm == "intake":
        return ("Router → specialists" if to == "specialists" else "Router → sent back",
                "Intake finished, so Policy, Damage and Fraud start work in parallel." if to == "specialists"
                else f"The claim cannot be assessed: {why}")
    if frm == "check_conflicts" and to == "challenge":
        return "Conflict check → challenge round", f"The agents disagree ({why}). Each one must defend or revise its verdict."
    if frm == "check_conflicts":
        return "Conflict check → Supervisor", "No open disagreement is left, so the reports go to the Supervisor."
    if to == "rework":
        return "Supervisor → rework", why.replace("supervisor asked", "The Supervisor asked")
    if to == "escalate":
        return "Harness → human escalation", f"Hard safety signals fired: {why}"
    return "Harness → final decision", "No safety signal fired, so the Supervisor's decision is final."


def steps(trace: dict) -> list[dict]:
    """One entry per trace event: {"title", "text", "kind", "agent"?, "verdict"?, "event": index}."""
    out = []
    for i, e in enumerate(trace["events"]):
        kind = e["type"]
        if kind == "agent_run":
            name, o = AGENT_NAMES[e["agent"]], e["output"] or {}
            if not e["valid"]:
                title, text = f"{name} agent failed", f"No valid report: {(e['error'] or '')[:160]}"
            elif e["agent"] == "supervisor":
                d = o.get("decision")
                title = f"Supervisor decides: {DECISION_STYLE.get(d, ('', '', '', d))[3]}"
                text = (o.get("key_reasons") or [""])[0]
            elif e["agent"] == "intake":
                flags = len(o.get("red_flags", []))
                title = f"Intake agent checks the data ({_tools_text(e)})"
                text = f"Status: {o.get('status')}. {flags} red flag(s) forwarded to the team."
            else:
                verb = {"initial": "reviews the claim", "rework": "re-checks (rework)"}.get(
                    e["phase"], "answers the challenge")
                title = f"{name} agent {verb} ({_tools_text(e)})"
                resp = f" Response: {o['challenge_response']}." if o.get("challenge_response") else ""
                text = f"Verdict: {o.get('verdict')} ({o.get('confidence')} confidence).{resp} " + \
                       ((o.get("evidence") or [""])[0])[:220]
            out.append({"title": title, "text": text, "kind": kind, "agent": e["agent"],
                        "verdict": o.get("verdict") or o.get("decision"), "event": i})
        elif kind == "route":
            title, text = _route_text(e)
            out.append({"title": title, "text": text, "kind": kind, "event": i})
        elif kind == "challenge_round":
            parts = [f"{a} vs {b}: {p['outcome']}" for p in e["pairs"] for a, b in [p["pair"]]]
            out.append({"title": f"Challenge round {e['round']} result", "text": "; ".join(parts),
                        "kind": kind, "event": i})
        elif kind == "rework":
            out.append({"title": f"Rework of {AGENT_NAMES[e['agent']]} done",
                        "text": f"Verdict {e['verdict_before']} → {e['verdict_after']}", "kind": kind, "event": i})
        elif kind == "terminal":
            d = e.get("decision") or e["outcome"]
            out.append({"title": "Finished: " + DECISION_STYLE.get(d, ("", "", "", d))[3], "text": "",
                        "kind": kind, "verdict": d, "event": i})
    return out


# ---------------- flow diagram ----------------

def _state_upto(trace: dict, upto: int | None) -> dict:
    """Replay events [0..upto] and collect what the diagram should show."""
    events = trace["events"] if upto is None else trace["events"][:upto + 1]
    s = {"visited": {"claim"}, "edges": {}, "verdict": {}, "tools": {}, "failed": set(), "decision": None,
         "pairs": [], "rework": [], "terminal": None, "active": None, "rounds": 0}

    def edge(a, b, label="", style="solid"):
        s["edges"][(a, b)] = (label, style)

    for e in events:
        t = e["type"]
        if t == "agent_run":
            a = e["agent"]
            s["active"] = a
            s["visited"].add(a)
            s["tools"][a] = s["tools"].get(a, 0) + len(e["tool_calls"])
            if not e["valid"]:
                s["failed"].add(a)
            o = e["output"] or {}
            if a == "supervisor":
                s["decision"] = o.get("decision")
            elif a != "intake":
                s["verdict"][a] = o.get("verdict")
            if a == "intake" and e["phase"] == "initial":
                edge("claim", "intake")
            if e["phase"].startswith("challenge"):
                s["visited"].add("challenge")
                edge("challenge", a, "re-check", "dashed")
        elif t == "route":
            frm, to = e["from"], e["to"]
            s["active"] = None
            if frm == "intake" and to == "specialists":
                for a in SPECIALISTS:
                    edge("intake", a)
            elif frm == "intake":
                s["visited"].add("sent_back"); edge("intake", "sent_back")
            elif frm == "check_conflicts":
                s["visited"].add("conflicts")
                for a in SPECIALISTS:
                    if a in s["visited"]:
                        edge(a, "conflicts")
                if to == "challenge":
                    s["visited"].add("challenge")
                    edge("conflicts", "challenge", f"{len(e['reasons'])} conflict(s)")
                else:
                    s["visited"].add("supervisor")
                    edge("conflicts", "supervisor", "no open conflict")
            elif frm == "supervisor":
                target = {"rework": "rework", "escalate": "escalated", "final": "final"}[to]
                s["visited"].add(target)
                edge("supervisor", target, {"rework": "send back", "escalate": "safety signal",
                                             "final": ""}[to])
        elif t == "challenge_round":
            s["rounds"] = e["round"]
            edge("challenge", "conflicts", f"round {e['round']} done")
            for p in e["pairs"]:
                s["pairs"].append((p["pair"][0], p["pair"][1], p["outcome"]))
        elif t == "rework":
            s["rework"].append(e["agent"])
            edge("rework", e["agent"], "re-check", "dashed")
            edge(e["agent"], "supervisor", "updated report", "dashed")
        elif t == "terminal":
            s["terminal"] = e.get("decision") or e["outcome"]
            s["active"] = None
    return s


def _node(nid, label, *, visited, border="#444444", fill="#ffffff", shape="box", active=False, extra=""):
    if not visited:
        return f'"{nid}" [label="{label}", shape={shape}, color="{GREY}", fontcolor="{GREY}", ' \
               f'fillcolor="#fafafa", style="rounded,filled,dashed"{extra}];'
    pen = 3 if active else 1.5
    return f'"{nid}" [label="{label}", shape={shape}, color="{border}", fillcolor="{fill}", ' \
           f'penwidth={pen}, style="rounded,filled"{extra}];'


def flow_dot(trace: dict, upto: int | None = None) -> str:
    """Graphviz DOT of the review: visited parts drawn solid with verdict colors, the rest dashed grey.
    `upto` = last event index to replay (None = the whole run)."""
    s = _state_upto(trace, upto)
    v = s["visited"]
    lines = ['digraph G {', 'rankdir=LR; nodesep=0.3; ranksep=0.45; bgcolor="transparent";',
             'node [fontname="Helvetica", fontsize=13, margin="0.15,0.07"];',
             'edge [fontname="Helvetica", fontsize=11, color="#555555", fontcolor="#555555"];']
    lines.append(_node("claim", f"Claim\\n{trace['claim_id']}", visited=True, shape="note", fill="#ffffff"))
    intake_label = f"{AGENT_ICONS['intake']} Intake agent\\n" + ("✗ failed" if "intake" in s["failed"] else
                                        f"{s['tools'].get('intake', 0)} tool calls" if "intake" in v else "data check")
    lines.append(_node("intake", intake_label, visited="intake" in v, active=s["active"] == "intake"))

    lines.append('subgraph cluster_spec { label="Specialists (work in parallel)"; fontname="Helvetica"; '
                 'fontsize=10; fontcolor="#666666"; color="#dddddd"; style="rounded";')
    for a in SPECIALISTS:
        verdict = None if a in s["failed"] else s["verdict"].get(a)
        icon, border, fill = VERDICT_STYLE.get(verdict, VERDICT_STYLE[None])
        status = "✗ failed" if a in s["failed"] else f"{icon} {verdict}" if verdict else "waiting"
        tools = f" · {s['tools'][a]} tools" if a in s["tools"] else ""
        lines.append(_node(a, f"{AGENT_ICONS[a]} {AGENT_NAMES[a]} agent\\n{status}{tools}", visited=a in v,
                           border=border, fill=fill, active=s["active"] == a))
    lines.append("}")

    lines.append(_node("conflicts", "Conflict\\ncheck", visited="conflicts" in v, shape="diamond",
                       extra=', fontsize=10'))
    rounds = f"\\n{s['rounds']} round(s)" if s["rounds"] else ""
    lines.append(_node("challenge", f"⚔️ Challenge{rounds}", visited="challenge" in v, shape="box",
                       border="#f47230", fill="#fdeee6"))
    d = s["decision"]
    dicon, dborder, dfill, _ = DECISION_STYLE.get(d, ("", "#444444", "#ffffff", ""))
    sup_label = f"{AGENT_ICONS['supervisor']} Supervisor" + (f"\\n{dicon} {d}" if d else "")
    lines.append(_node("supervisor", sup_label, visited="supervisor" in v, border=dborder, fill=dfill,
                       active=s["active"] == "supervisor"))
    rw = f"\\n({', '.join(s['rework'])})" if s["rework"] else ""
    lines.append(_node("rework", f"🔁 Rework{rw}", visited="rework" in v))
    term = s["terminal"]
    for nid, key, text in (("final", term if term not in ("escalated", "sent_back") else None, "Final decision"),
                           ("escalated", "escalated", "Human\\nreviewer"), ("sent_back", "sent_back", "Sent back")):
        icon, border, fill, words = DECISION_STYLE.get(key, ("", "#444444", "#ffffff", ""))
        label = f"{text}\\n{icon} {key}" if key and nid == "final" else text
        lines.append(_node(nid, label, visited=nid in v, border=border, fill=fill, shape="box",
                           extra=', peripheries=2' if nid in v and term else ""))

    # skeleton edges (grey) so the whole design is visible; taken edges drawn over them
    skeleton = [("claim", "intake"), ("intake", "sent_back"), ("conflicts", "challenge"),
                ("conflicts", "supervisor"), ("supervisor", "rework"), ("supervisor", "final"),
                ("supervisor", "escalated")] + [("intake", a) for a in SPECIALISTS] + \
               [(a, "conflicts") for a in SPECIALISTS]
    for a, b in skeleton:
        if (a, b) not in s["edges"]:
            lines.append(f'"{a}" -> "{b}" [color="{GREY}", style=dashed, arrowsize=0.6];')
    for (a, b), (label, style) in s["edges"].items():
        lines.append(f'"{a}" -> "{b}" [label="{label}", style={style}, penwidth=1.8, color="#333333"];')
    for a, b, res in s["pairs"]:
        col = {"compatible": "#6a4ce2", "resolved": "#0aac23", "conflict": "#dc3c3d"}.get(res, "#6a4ce2")
        lines.append(f'"{a}" -> "{b}" [dir=both, style=dotted, color="{col}", fontcolor="{col}", '
                     f'label="challenged: {res}", constraint=false, penwidth=1.6];')
    lines.append("}")
    return "\n".join(lines)


# ---------------- timeline ----------------

def timeline_rows(trace: dict) -> list[dict]:
    """One row per agent run with start/end seconds since the claim started (events store end time)."""
    runs = [e for e in trace["events"] if e["type"] == "agent_run"]
    if not runs:
        return []
    t0 = min(e["t"] - e["seconds"] for e in runs)
    rows = []
    for e in runs:
        o = e["output"] or {}
        phase = "challenge" if e["phase"].startswith("challenge") else e["phase"]
        rows.append({
            "agent": AGENT_NAMES[e["agent"]], "phase": phase,
            "start": round(e["t"] - e["seconds"] - t0, 1), "end": round(e["t"] - t0, 1),
            "seconds": round(e["seconds"], 1),
            "result": "failed" if not e["valid"] else (o.get("verdict") or o.get("decision") or o.get("status") or ""),
            "tools": _tools_text(e), "llm_calls": e["llm_calls"], "tokens": e["tokens"],
        })
    return rows


def agent_runs(trace: dict, agent: str) -> list[dict]:
    return [e for e in trace["events"] if e["type"] == "agent_run" and e["agent"] == agent]


def agent_summary(trace: dict) -> list[dict]:
    """One card per agent: final verdict (or decision/status), first verdict if it changed,
    confidence, total tool calls and runs. Used for the 'team at a glance' row."""
    cards = []
    for a in ("intake", "policy", "damage", "fraud", "supervisor"):
        runs = agent_runs(trace, a)
        valid = [e["output"] for e in runs if e["valid"] and e["output"]]
        key = "decision" if a == "supervisor" else "status" if a == "intake" else "verdict"
        first = valid[0].get(key) if valid else None
        final = valid[-1].get(key) if valid else None
        cards.append({
            "agent": a, "name": AGENT_NAMES[a], "icon": AGENT_ICONS[a],
            "result": final if valid else ("failed" if runs else "did not run"),
            "first": first if first != final else None,
            "confidence": valid[-1].get("confidence") if valid else None,
            "tools": sum(len(e["tool_calls"]) for e in runs), "runs": len(runs),
            "failed_runs": sum(not e["valid"] for e in runs),
        })
    return cards
