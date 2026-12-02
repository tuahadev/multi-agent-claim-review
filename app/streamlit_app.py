"""Streamlit UI for the multi-agent claim review system.

    .venv/Scripts/streamlit run app/streamlit_app.py

Flow: pick a claim -> read its narrative -> run the agents -> watch each step -> see the decision.
"Saved run" replays a stored trace (results/traces/, free). "Live" calls the real Gemini agents
(key in .env, about $0.05 and 2-3 minutes per claim).
"""
import html
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json            # noqa: E402
import matplotlib      # noqa: E402
matplotlib.use("Agg")  # charts are drawn off the main thread; a GUI backend crashes there
import pandas as pd    # noqa: E402
import streamlit as st  # noqa: E402

from src.ui import trace_view as V  # noqa: E402
from src.ui.plain import plain_findings, plain_why  # noqa: E402

st.set_page_config(page_title="Multi-Agent Claim Review", page_icon="🛡️", layout="wide")
esc = html.escape
STEP_DELAY = float(os.getenv("CLAIM_APP_STEP_DELAY", "0.8"))   # replay speed (tests set 0)
SAVED_SETS = ["Test claims, version 2 (current system)", "Validation claims, version 2"]
STEP_ICONS = {"route": "🔀", "challenge_round": "⚔️", "rework": "🔁", "terminal": "🏁"}

CSS = """
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px;}
.cr-claim {border: 1px solid #e3e6eb; border-radius: 12px; padding: 16px 20px; background: #fafbfc;}
.cr-claim .facts {color: #444; font-size: 0.9rem; margin-bottom: 8px;}
.cr-claim .story {color: #191919; line-height: 1.55;}
.cr-banner {border-radius: 14px; padding: 16px 22px; border: 1px solid var(--c); border-left: 8px solid var(--c);
  background: var(--f); margin: 8px 0 14px;}
.cr-banner .big {font-size: 1.45rem; font-weight: 700; color: #191919;}
.cr-banner .sub {color: #3d3d3d; font-size: 0.88rem; margin-top: 4px;}
.cr-tiles {display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; margin-bottom: 14px;}
.cr-tile {border-radius: 12px; padding: 10px 12px; background: #fff; border: 1px solid #e3e6eb; border-top: 5px solid var(--c);}
.cr-tile .h {font-weight: 600; color: #191919;}
.cr-tile .pill {display: inline-block; margin-top: 6px; padding: 1px 10px; border-radius: 999px; background: var(--f);
  color: #191919; font-size: 0.85rem; border: 1px solid var(--c); font-weight: 600;}
.cr-tile .chg {font-size: 0.78rem; color: #555; margin-top: 4px;}
.cr-step {border-left: 4px solid #257de0; background: #f1f6fd; padding: 8px 14px; border-radius: 0 8px 8px 0;}
.cr-step .t {font-weight: 600; color: #191919;}
.cr-step .d {color: #555; font-size: 0.88rem; margin-top: 2px;}
.cr-why {font-size: 1.05rem; color: #191919; background: #f7f8fa; border-radius: 10px; padding: 12px 16px;
  margin-bottom: 8px; line-height: 1.5;}
.cr-find .tl {background: #f7f8fa; border-radius: 8px; padding: 6px 12px; margin: 2px 0 6px; font-size: 0.88rem; color: #333;}
.cr-find .tl ul {margin: 2px 0 0 0;}
.cr-find {border-bottom: 1px solid #eceef1; padding: 10px 2px 6px;}
.cr-find .t {font-weight: 700; color: #191919;}
.cr-find .h {color: #191919; margin: 2px 0 2px;}
.cr-find ul {margin: 2px 0 4px 0; color: #444; font-size: 0.92rem;}
.cr-kpis {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin: 6px 0 18px;}
.cr-kpi {border: 1px solid #e3e6eb; border-radius: 12px; padding: 14px 16px; background: #fff;}
.cr-kpi .v {font-size: 1.55rem; font-weight: 700; color: #191919;}
.cr-kpi .l {color: #444; font-size: 0.88rem; font-weight: 600;}
.cr-kpi .d {color: #666; font-size: 0.8rem; margin-top: 2px;}
</style>
"""


def style_for(value: str | None) -> tuple[str, str, str]:
    """(icon, border color, fill) for a verdict / decision / status; always shown next to its word."""
    if value in V.DECISION_STYLE:
        icon, border, fill, _ = V.DECISION_STYLE[value]
        return icon, border, fill
    value = {"complete": "ok", "failed": "reject"}.get(value, value)
    return V.VERDICT_STYLE.get(value, V.VERDICT_STYLE[None])


# ---------------- data ----------------

@st.cache_data
def saved_runs() -> dict[str, str]:
    """claim_id -> run-set label, for every claim that has a saved v2 run."""
    out = {}
    for label in SAVED_SETS:
        if label in V.available_run_sets():
            out.update({c: label for c in V.list_claims(label)})
    return out


@st.cache_data
def claim_ids() -> list[str]:
    from src.eval.evaluate import labels
    return sorted({**labels("val"), **labels("test")})


@st.cache_data
def claim_record(claim_id: str) -> tuple[dict, str]:
    from src.tools.claim_store import get_claim
    from src.tools.narrative import generate_narrative
    c = get_claim(claim_id)   # fraud label already removed
    return c, generate_narrative(c)


@st.cache_data
def true_label(claim_id: str) -> int | None:
    from src.eval.evaluate import labels
    return {**labels("val"), **labels("test")}.get(claim_id)


# ---------------- pieces ----------------

def show_claim(claim_id: str):
    rec, narrative = claim_record(claim_id)
    facts = (f"<b>{esc(rec['incident_type'])}</b> · {esc(rec['incident_severity'])} · "
             f"total claimed <b>${rec['total_claim_amount']:,}</b> · {esc(rec['incident_date'])} · "
             f"{rec['auto_year']} {esc(rec['auto_make'])} {esc(rec['auto_model'])}")
    st.markdown(f"<div class='cr-claim'><div class='facts'>{facts}</div>"
                f"<div class='story'>{esc(narrative)}</div></div>", unsafe_allow_html=True)


def step_card(step: dict, number: int, total: int) -> str:
    icon = V.AGENT_ICONS.get(step.get("agent"), STEP_ICONS.get(step["kind"], "•"))
    detail = f"<div class='d'>{esc(step['text'])}</div>" if step["text"] else ""
    return (f"<div class='cr-step'><div class='t'>{icon} Step {number} of {total}: {esc(step['title'])}</div>"
            f"{detail}</div>")


def replay(trace: dict, diagram, step_box):
    """Animate a saved run: the diagram fills in one step at a time."""
    story = V.steps(trace)
    for i, s in enumerate(story):
        diagram.graphviz_chart(V.flow_dot(trace, upto=s["event"]), width="stretch")
        step_box.markdown(step_card(s, i + 1, len(story)), unsafe_allow_html=True)
        time.sleep(STEP_DELAY)


def run_live(claim_id: str, diagram, step_box) -> dict:
    """Run the real agents; the diagram and step line update as each agent finishes."""
    from src.harness.graph import build_graph
    from src.harness.run import review_claim
    events: list[dict] = []

    def on_events(new):
        events.extend(new)
        partial = {"claim_id": claim_id, "events": events}
        story = V.steps(partial)
        diagram.graphviz_chart(V.flow_dot(partial), width="stretch")
        step_box.markdown(step_card(story[-1], len(story), len(story)), unsafe_allow_html=True)

    out_dir = Path(os.getenv("CLAIM_APP_RUNS_DIR", ROOT / "runs" / "ui"))   # tests point this at a temp folder
    return review_claim(claim_id, build_graph(), out_dir=out_dir, on_events=on_events)


def show_result(trace: dict):
    out = V.outcome(trace)
    icon, border, fill = style_for(out)
    words = V.DECISION_STYLE.get(out, ("", "", "", out))[3]
    t = trace["totals"]
    lab = true_label(trace["claim_id"])
    truth = "" if lab is None else (f" · For evaluation only, the dataset says this claim was "
                                    f"<b>{'fraud' if lab else 'not fraud'}</b> (agents never see this)")
    st.markdown(f"<div class='cr-banner' style='--c:{border}; --f:{fill}'><div class='big'>{icon} {esc(words)}</div>"
                f"<div class='sub'>{t['llm_calls']} LLM calls · {t['tool_calls']} tool calls · "
                f"{trace['challenge_rounds']} challenge round(s) · {trace['seconds']:.0f} s{truth}</div></div>",
                unsafe_allow_html=True)

    tiles = []
    for c in V.agent_summary(trace):
        i, b, f = style_for(c["result"])
        change = f"<div class='chg'>changed from {esc(str(c['first']))}</div>" if c["first"] else ""
        tiles.append(f"<div class='cr-tile' style='--c:{b}; --f:{f}'><div class='h'>{c['icon']} {c['name']}</div>"
                     f"<div class='pill'>{i} {esc(str(c['result']).replace('_', ' '))}</div>{change}</div>")
    st.markdown("<div class='cr-tiles'>" + "".join(tiles) + "</div>", unsafe_allow_html=True)

    sup = trace["state"].get("supervisor") or {}
    st.markdown(f"<div class='cr-why'><b>Why:</b> {esc(plain_why(trace))}</div>", unsafe_allow_html=True)
    if sup.get("explanation"):
        with st.expander("The Supervisor's original note (detailed, uses policy rule codes)"):
            st.write(sup["explanation"])

    with st.expander("What each agent did, in plain words", expanded=True):
        for item in plain_findings(trace):
            points = "".join(f"<li>{esc(p)}</li>" for p in item["points"])
            tools = ""
            if item["tools"]:
                tools = "<div class='tl'>🧰 <b>Tools it used</b><ul>" + "".join(
                    (f"<li><code>{esc(t.split(': ', 1)[0].split(' (')[0])}</code>"
                     + (f" ({esc(t.split(': ', 1)[0].split(' (', 1)[1])}" if " (" in t.split(": ", 1)[0] else "")
                     if not t.startswith("No tools") else f"<li>{esc(t.split(': ', 1)[0])}")
                    + (f": {esc(t.split(': ', 1)[1])}" if ": " in t else "")
                    + "</li>" for t in item["tools"]) + "</ul></div>"
            st.markdown(f"<div class='cr-find'><div class='t'>{item['icon']} {esc(item['title'])}</div>"
                        f"<div class='h'>{esc(item['headline'])}</div><ul>{points}</ul>{tools}</div>",
                        unsafe_allow_html=True)


# ---------------- pages ----------------

def page_review():
    st.title("🛡️ Review a claim")
    st.caption("Pick a claim, read it, then let the five agents review it.")
    saved = saved_runs()
    ids = claim_ids()
    default = ids.index("C0431") if "C0431" in ids else 0

    # 1. select a claim
    claim_id = st.selectbox("1 · Choose a claim", ids, index=default,
                            format_func=lambda c: f"{c}  ·  saved run available" if c in saved else c)
    if st.session_state.get("claim") != claim_id:            # new claim: clear the old result
        st.session_state.update(claim=claim_id, trace=None)

    # 2. read it
    st.markdown("**2 · The claim**")
    show_claim(claim_id)

    # 3. run the agents
    st.markdown("**3 · Run the agents**")
    options = (["Saved run (free, instant)"] if claim_id in saved else []) + ["Live with Gemini (about $0.05, 2-3 min)"]
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    mode = c1.radio("How", options, horizontal=True, label_visibility="collapsed")
    live = mode.startswith("Live")
    if live:
        st.caption("Live mode calls the paid Gemini API with the key in .env.")
    go = c2.button("Run the agents", type="primary", icon="▶️", width="stretch")

    diagram, step_box = st.empty(), st.empty()
    if go:
        if live:
            trace = run_live(claim_id, diagram, step_box)
        else:
            trace = V.load_trace(saved[claim_id], claim_id)
            replay(trace, diagram, step_box)
        st.session_state.trace = trace
    elif st.session_state.get("trace"):
        trace = st.session_state.trace
        diagram.graphviz_chart(V.flow_dot(trace), width="stretch")
    else:
        return

    # 4. result
    st.markdown("**4 · Result**")
    show_result(st.session_state.trace)


def page_results():
    st.title("📊 Results")
    st.caption("How well the system did on 60 held-out test claims (15 fraud).")
    m = json.loads((ROOT / "results" / "metrics.json").read_text())
    d = m["decisions"]
    v2 = d["multi_agent_v2"]["strict_escalated_excluded"]
    kpis = [(f"{v2['confusion']['tp']} of 15", "Fraud claims caught", "by the agent team (v2)"),
            (f"{v2['confusion']['fp']} of 45", "Honest claims wrongly flagged", "by the agent team (v2)"),
            (f"{v2['f1']:.2f}", "F1 score (agent team)", "balance of catching fraud and avoiding false alarms")]
    tiles = lambda items: st.markdown("<div class='cr-kpis'>" + "".join(   # noqa: E731
        f"<div class='cr-kpi'><div class='l'>{l}</div><div class='v'>{v}</div><div class='d'>{dd}</div></div>"
        for v, l, dd in items) + "</div>", unsafe_allow_html=True)
    tiles(kpis)

    q = (m.get("agent_quality") or {}).get("v2")
    if q:
        st.markdown("**How the agents performed (v2)**")
        r, fa, ex = q["reliability"], q["fraud_agent_alone"], q["explanation_accuracy"]
        tiles([
            (f"{r['broken_reports']} broken", "Reliability",
             f"agent reports in {r['agent_runs']} runs; {r['failed_tool_calls']} of {r['tool_calls']} tool calls failed"),
            (f"F1 {fa['f1']:.2f}", "Fraud agent on its own",
             f"caught {fa['confusion']['tp']} of 15 fraud, {fa['confusion']['fp']} false alarms "
             f"(whole team: F1 {v2['f1']:.2f})"),
            (f"{ex['numbers_grounded_rate']:.0%}", "Explanation accuracy",
             f"of {ex['numbers_checked']} amounts and scores in the explanations match the real data "
             f"({ex['explanations_fully_grounded']} of {ex['explanations_checked']} fully correct)"),
        ])

    names = {"single_prompt": "Single LLM prompt", "multi_agent_v2": "Agent team v2"}
    from src.eval.figures import outcomes_by_system
    st.pyplot(outcomes_by_system(m, systems=names), width="stretch")
    st.dataframe(pd.DataFrame([{"system": n, **{k: d[key]["strict_escalated_excluded"][k]
                                                for k in ("precision", "recall", "f1")}}
                               for key, n in names.items() if key in d]), hide_index=True, width="stretch")
    st.caption("Full analysis: notebooks/evaluation.ipynb")


st.markdown(CSS, unsafe_allow_html=True)
_PAGES = [(page_review, "Review a claim", "🛡️"), (page_results, "Results", "📊")]
_START = os.getenv("CLAIM_APP_START_PAGE", "page_review")   # lets tests open any page
st.navigation([st.Page(f, title=t, icon=i, default=f.__name__ == _START) for f, t, i in _PAGES]).run()
