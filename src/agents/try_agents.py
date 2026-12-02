"""Phase 3 check: run each agent on one claim, no orchestration (no routing, no challenges).

    python -m src.agents.try_agents C0123
"""
import json
import sys
import warnings

warnings.filterwarnings("ignore")

from src.agents.agents import run_damage, run_fraud, run_intake, run_policy, run_supervisor  # noqa: E402


def show(r):
    print(f"\n=== {r.agent.upper()}  valid={r.valid}  llm_calls={r.llm_calls}  tokens={r.tokens}  "
          f"cached={r.cached_calls}  {r.seconds}s")
    for t in r.tool_calls:
        print(f"   tool: {t['tool']}({t['args']})  ok={t['ok']}" + (f"  error={t['error']}" if t["error"] else ""))
    if r.error:
        print("   ERROR:", r.error)
    print(json.dumps(r.output, indent=2))


def main(claim_id: str):
    intake = run_intake(claim_id); show(intake)
    reports = {"intake": intake.output}
    for fn in (run_policy, run_damage, run_fraud):
        r = fn(claim_id, intake.output); show(r)
        reports[r.agent] = r.output
    sup = run_supervisor(claim_id, reports); show(sup)


if __name__ == "__main__":
    main(sys.argv[1])
