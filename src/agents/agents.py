"""The five agents. Each is one call to `run_agent_loop` with its own prompt, tools and
output schema. `context` lets the harness (Phase 4) pass extra instructions, e.g. a
challenge from another agent or a rework request from the Supervisor.
"""
import json

from src.agents import prompts, schemas
from src.agents.llm import AgentResult, run_agent_loop
from src.tools.claim_store import get_claim
from src.tools.narrative import generate_narrative
from src.paths import policy_file, system_version

AGENT_TOOLS = {
    "intake": ["validate_fields", "lookup_reference"],
    "policy": ["check_limits", "search_policy"],
    "damage": ["typical_range_deviation", "find_similar_claims"],
    "fraud": ["score_fraud", "explain_fraud_score", "find_similar_fraud_cases"],
    "supervisor": [],
}


def _claim_block(claim_id: str) -> str:
    claim = get_claim(claim_id)   # label already stripped by claim_store
    return (f"CLAIM {claim_id}\n\nNarrative:\n{generate_narrative(claim)}\n\n"
            f"Record:\n{json.dumps(claim, separators=(',', ':'))}")


def _intake_block(intake: dict | None) -> str:
    if not intake:
        return ""
    flags = "\n".join(f"- {f}" for f in intake.get("red_flags", [])) or "- none"
    return f"\n\nIntake summary: {intake.get('summary', '')}\nRed flags forwarded by Intake:\n{flags}"


def _context_block(context: str | None) -> str:
    return f"\n\nADDITIONAL INSTRUCTIONS FROM THE TEAM:\n{context}" if context else ""


def run_intake(claim_id: str, context: str | None = None) -> AgentResult:
    task = _claim_block(claim_id) + _context_block(context) + "\n\nReview this claim's data."
    return run_agent_loop("intake", prompts.INTAKE, task, AGENT_TOOLS["intake"], schemas.INTAKE)


def _specialist(name: str, prompt: str, schema: dict, claim_id: str, intake: dict | None,
                context: str | None, challenge: bool) -> AgentResult:
    task = (_claim_block(claim_id) + _intake_block(intake) + _context_block(context)
            + f"\n\nUse claim_id \"{claim_id}\" in tool calls.")
    schema = schemas.with_challenge(schema) if challenge else schema
    return run_agent_loop(name, prompt, task, AGENT_TOOLS[name], schema)


def run_policy(claim_id, intake=None, context=None, challenge=False) -> AgentResult:
    return _specialist("policy", prompts.POLICY, schemas.POLICY, claim_id, intake, context, challenge)


def run_damage(claim_id, intake=None, context=None, challenge=False) -> AgentResult:
    return _specialist("damage", prompts.DAMAGE, schemas.DAMAGE, claim_id, intake, context, challenge)


def run_fraud(claim_id, intake=None, context=None, challenge=False) -> AgentResult:
    prompt = prompts.FRAUD if system_version() == "v1" else prompts.FRAUD_V2
    return _specialist("fraud", prompt, schemas.FRAUD, claim_id, intake, context, challenge)


def run_supervisor(claim_id: str, reports: dict[str, dict], context: str | None = None) -> AgentResult:
    body = "\n\n".join(f"{name.upper()} REPORT:\n{json.dumps(r, indent=1)}" for name, r in reports.items())
    task = _claim_block(claim_id) + "\n\n" + body + _context_block(context) + "\n\nMake the final recommendation."
    v1 = system_version() == "v1"
    return run_agent_loop("supervisor", prompts.SUPERVISOR if v1 else prompts.SUPERVISOR_V2, task, [],
                          schemas.SUPERVISOR if v1 else schemas.SUPERVISOR_V2, max_steps=1)


def run_single_prompt(claim_id: str) -> AgentResult:
    """Ablation baseline: one LLM call, the whole policy in the prompt, no tools, no team.
    Kept at v1 (three decisions, v1 policy) as the fixed Phase 5 baseline."""
    from src.paths import POLICY
    system = prompts.SINGLE.format(policy=(POLICY / "archive" / "policy_rules_v1.md").read_text(encoding="utf-8"))
    task = _claim_block(claim_id) + "\n\nMake your recommendation."
    return run_agent_loop("single_prompt", system, task, [], schemas.SINGLE, max_steps=1)
