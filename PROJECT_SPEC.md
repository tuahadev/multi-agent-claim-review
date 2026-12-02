# Multi-Agent Insurance Claim Review System — Project Spec

**Course:** Agentic AI, FAST-NUCES Karachi
**Team:** Farrukh Imran (23K-0776), Syed Tuaha Ahmed (23K-0713)

This document is the full build spec for the project. It is meant to be dropped into the
repo root (e.g. as `CLAUDE.md` or referenced at the start of a Claude Code session) so an
agentic coding assistant has complete context without needing the conversation that produced it.

---

## 1. What this system does

A claim comes in with raw field data (policy details, incident details, claimed amounts).
Instead of one person or one model deciding on it, a team of five LLM-powered agents reviews
it the way a claims department would: each agent has a narrow role, its own tools, and makes
its own decisions about which tools to use and when. Agents write findings to a shared record,
challenge each other when conclusions conflict, and a Supervisor agent produces the final
recommendation — **approve**, **investigate further**, or **reject** — with a plain-language
explanation. Low-confidence or conflicting cases are escalated to a human instead of being
auto-decided.

**This is explicitly a multi-agent system, not a pipeline.** The distinguishing property to
preserve throughout implementation: agents make real conditional decisions based on their own
and each other's outputs (which tool to call, whether to challenge, whether to request rework),
rather than following a fixed sequence of steps that merely looks like separate agents.

Every such decision point must be **observable in the trace and measurable in evaluation**
(see §8) — if a decision never varies across claims, it is not a real decision.

---

## 2. Dataset

**Source:** `insurance_claims.csv` from the `insurancedata` GitHub repo.
**Raw file URL:** `https://github.com/mwitiderrick/insurancedata/raw/refs/heads/master/insurance_claims.csv`

~1,000 rows, 39 columns, no missing values (uses `"?"` as a placeholder for some unknowns).

**Column groups:**
- **Policy:** `months_as_customer`, `policy_number`, `policy_bind_date`, `policy_state`, `policy_csl`, `policy_deductable`, `policy_annual_premium`, `umbrella_limit`
- **Customer:** `age`, `insured_zip`, `insured_sex`, `insured_education_level`, `insured_occupation`, `insured_hobbies`, `insured_relationship`, `capital-gains`, `capital-loss`
- **Incident:** `incident_date`, `incident_type`, `collision_type`, `incident_severity`, `authorities_contacted`, `incident_state`, `incident_city`, `incident_location`, `incident_hour_of_the_day`, `number_of_vehicles_involved`, `property_damage`, `bodily_injuries`, `witnesses`, `police_report_available`
- **Claim amounts:** `total_claim_amount`, `injury_claim`, `property_claim`, `vehicle_claim`
- **Vehicle:** `auto_make`, `auto_model`, `auto_year`
- **Label:** `fraud_reported` (Y/N, ~25% positive — imbalanced, do not judge on accuracy alone)

**Known dataset characteristic — plan for it:** this dataset is synthetic, and a small number of
features (notably `incident_severity = "Major Damage"` and certain `insured_hobbies` values) are
very strongly predictive of `fraud_reported`. Expect a tree model to score well largely on those
features. Consequence: the classifier is *unlikely* to be the weak link; the more likely outcome
is that classifier-alone is competitive with the full system on raw label agreement. The project's
claimed value of the multi-agent system should therefore rest on explanation quality, correct
escalation of borderline cases, and catching policy/limit issues the classifier cannot see — not
on beating the classifier's accuracy (see §8).

**Known gaps to handle synthetically:**
- No `filed_date` column — only `incident_date`. Synthesize a filed date (e.g. most claims 0–25 days after incident, a minority 26–60 days late) if a filing-timeliness check is wanted.
- No written claim narratives — generate a short natural-language description per claim from its fields so agents have text to reason over. **Narrative generation must never read `fraud_reported`**, and must not be conditioned on it in any way (e.g. don't make fraud claims sound more suspicious).
- No real policy document — the team writes the policy rules document itself.

**Data prep steps:**
1. Drop the empty trailing column and identifier columns (e.g. `policy_number`).
2. Replace `"?"` with an explicit `"unknown"` category; encode categoricals.
3. Engineer features: claim amount vs. premium ratio, days between `policy_bind_date` and `incident_date`, proportion of total claim that is injury-related.
4. Stratified split 70% train / 15% validation / 15% test, preserving the fraud ratio in each split. Test set untouched until final evaluation.
5. Any reference statistics used by tools (typical claim ranges per incident type/severity, similar-claims index, encoders, scalers) are fit on the **training split only**.

---

## 3. Agents

Each agent is an LLM call with a role-specific system prompt, a bounded tool list, and read/write
access to a shared claim record (the harness-managed state — see §5). Agents return **structured
JSON**, not free text, so the harness and other agents can consume their output reliably.

### Common output contract

Policy, Damage, and Fraud agents all return a comparable core so disagreement can be detected
mechanically (see §5):

```json
{
  "agent": "policy | damage | fraud",
  "verdict": "ok | concern | reject",
  "confidence": "low | medium | high",
  "evidence": ["short, specific fact or tool result", "..."],
  "tools_called": ["tool_name", "..."],
  "notes": "free text, optional"
}
```

Agent-specific fields (e.g. `fraud_score`, `shap_top_features`, `deviation_pct`) are added
alongside this core, never instead of it.

### Intake Agent
Reads the raw claim and writes a clean summary. Deterministic checks (missing fields, `"?"`
values, type/range errors) are done by the field-validator **tool**, not by LLM reasoning. The
agent's own job is the judgment call the tool can't make:
- Classify each flagged anomaly as **data error** (e.g. `"?"` in `collision_type` for a
  non-collision incident → benign) or **potential red flag** (e.g. `police_report_available = "?"`
  on a high-value claim with bodily injuries → worth forwarding).
- Forward red flags to the shared state so downstream agents (especially Fraud) can see them.
- Decide `complete` vs. `send_back`.

Tools: field validator, data lookup.

### Policy Agent
Decides whether the claim fits the policy. Tools: policy-rules retrieval (vector search), limits
checker (deductible, coverage limit, umbrella limit vs. claimed amount).

Tool selection must be genuinely conditional. Expected behavior, stated in the system prompt
as guidance (not hard-coded):

| Situation | Expected tools |
|---|---|
| Single-vehicle / parked-car claim, amounts well within limits | limits checker only |
| Multi-vehicle collision, bodily injuries, or property damage involved | limits checker + policy-rules retrieval (liability/injury clauses) |
| Vehicle theft | policy-rules retrieval (theft clauses); limits checker only if amount is near a limit |
| Claimed amount near or above a coverage/umbrella limit | both |

Evaluation checks whether actual tool calls vary across claims in roughly this way (§8).

### Damage Agent
Judges whether injury/property/vehicle amounts are reasonable. Tools: similar-past-claims lookup,
a function computing deviation from the typical range for that incident type/severity (ranges
computed from the training split only). Explains whether anything looks inflated. Should call the
similar-claims lookup only when the deviation tool reports something outside the typical range,
rather than every time.

### Fraud Agent
Estimates fraud likelihood. Tools: trained fraud classifier (wrapped as a tool call), SHAP
explainer for that score, similar-past-fraud-case lookup. **Must never see the true
`fraud_reported` label at inference time** — this is a hard guardrail, not a suggestion.

Evidence-gathering policy (concrete, so the decision is measurable):
1. Always call the classifier first.
2. If the score is **clearly low (< 0.3) or clearly high (> 0.7)** and Intake forwarded no red
   flags, the agent may commit with only the score plus a SHAP explanation for high scores.
3. If the score is in the **uncertain band (0.3–0.7)**, or Intake forwarded red flags, the agent
   should call SHAP *and* the similar-fraud-case lookup before committing.

Band thresholds are tuned on the validation split in Phase 1 and stored as config, not hard-coded
in prompts.

### Supervisor Agent
Reads all reports, resolves disagreements, writes the final decision + plain-language reasoning.
Can send the claim back to a specific agent for rework if reports conflict or something's missing.

Escalation to a human is triggered by **hard signals computed by the harness**, not the LLM's
self-reported confidence (LLM self-confidence is poorly calibrated):
- Fraud score is in the uncertain band and the agents' verdicts are not unanimous, **or**
- A disagreement is still unresolved after the challenge-round cap, **or**
- A rework request did not close the gap it was raised for, **or**
- Any agent's output failed schema validation after retry.

The Supervisor may *additionally* recommend escalation, but cannot override a hard-signal
escalation into an auto-decision.

**Risk note / fallback plan:** The Fraud Agent + classifier is the highest-effort piece (ML
tuning, SHAP integration). Build and validate the classifier in isolation *first* (see §7,
Phase 1). If precision/recall on the validation split are poor after reasonable tuning effort,
fold fraud-risk reasoning into the Damage Agent instead of running it as a dedicated agent with
SHAP, rather than letting it stall the whole build. (Given the dataset characteristic in §2, a
weak classifier is not the expected outcome.)

---

## 4. Tools (not agents — plain functions/wrapped calls agents choose to invoke)

| Tool | Purpose |
|---|---|
| Field validator | Checks a claim record for missing/malformed fields |
| Data lookup | Looks up supporting reference data for Intake |
| Policy rules retrieval | Vector search (FAISS or Chroma) over the team-authored policy document |
| Limits checker | Compares claimed amount against deductible/coverage/umbrella limits |
| Typical-range deviation | Deviation of each claim component from the training-split range for that incident type/severity |
| Similar-claims lookup | Retrieves comparable past claims (built from the **training split only** — no test leakage) |
| Fraud classifier | Trained model (logistic regression / XGBoost) returning a fraud-likelihood score |
| SHAP explainer | Produces a feature-attribution explanation for a given classifier score |

Every tool needs a clear name, description, and input schema so agents can select correctly —
test each tool standalone before wiring it to any agent.

---

## 5. Orchestration / Harness

This is the scaffolding code around the agents — not agent reasoning, but what calls agents,
manages state, and decides what runs next. Build this deliberately; it's where the "genuinely
agentic, not a disguised pipeline" claim either holds up or falls apart.

**Shared state object:** holds the claim data, Intake's forwarded red flags, each agent's findings
as added, current challenge round number, rework history, escalation reasons, and the final
decision. All agents read/write through this; they don't manage it.

**Tool-execution loop:** parses an agent's tool-call request, validates input against the tool's
schema, executes, catches/reports failures, returns the result to the agent.

**Disagreement definition** (pure function over the common output contract in §3):
- Two agents **disagree** if their verdicts differ by two levels (`ok` vs. `reject`), **or** differ
  by one level and both have `confidence` of `medium` or `high`.
- Fraud risk is **high** if `fraud_score` exceeds the upper band threshold.

**Routing (conditional edges):**
- After Intake: complete → continue; incomplete → send back.
- After Policy/Damage/Fraud run (sequential first; parallel only if time permits — see §7):
  if fraud risk is high or any two agents disagree, trigger a challenge round.
- Challenge round: the disagreeing agents each receive the other's output and must either
  defend their verdict with new evidence (may call tools again) or revise it. **Configurable
  cap, hard maximum of 2 rounds in code** — start at 1 during development, raise to 2 once stable.
  The ceiling is a fixed safety rail, not a judgment call for the agent.
- After Supervisor: if no hard escalation signal and reports consistent → final decision; if a
  gap/conflict remains → request rework from a specific agent (max 1 rework per agent per claim);
  if a hard escalation signal fires → escalate to human.

**Routing functions** — write each as a small, independently unit-tested pure function, e.g.:
- `agents_disagree(a_out, b_out) -> bool`
- `should_trigger_challenge_round(policy_out, damage_out, fraud_out, round_no) -> bool`
- `escalation_reasons(state) -> list[str]` (empty list = no escalation)
- `next_after_supervisor(state, supervisor_out) -> Literal["final", "rework", "escalate"]`

so the conditional/autonomous behavior can actually be verified, not just asserted in the report.

**Output validation/retry:** validate each agent's JSON against its expected schema; on failure,
retry once, then fall back / flag as a reliability failure (feeds the reliability metric in §8
and is itself an escalation signal).

**Human-escalation exit path:** a defined terminal state with recorded reasons, not a silent failure.

**Logging/tracing:** log every state transition, tool call, and agent output per claim run from
day one — this is both your debugging tool and your evaluation data source.

**LLM response cache:** cache responses keyed on (agent, prompt, inputs, model) during
development so re-running the graph after a harness change doesn't spend API quota. Disable the
cache for the run-to-run consistency measurement in §8.

---

## 6. Tech stack

- **Python** with `pandas`, `scikit-learn`, `xgboost`, `shap` for data work and the fraud model.
- **LangGraph** for the agent graph, routing, and challenge-round loop.
- **LLM via API** — a free-tier option (Gemini, or Llama on Groq). Use one provider/model for all
  agents to avoid an extra debugging variable.
- **Vector store:** FAISS or Chroma, for Policy Agent's retrieval over the policy document.
- **Streamlit** for a page showing a submitted claim, each agent's steps/tool calls, challenge
  rounds, and the final decision.

**API budget constraint:** one claim through the full system costs roughly 10–25 LLM calls
(5 agents + tool-call turns + challenge rounds + rework). Free tiers have per-minute and per-day
request limits. Plan evaluation around this (see §8 sample sizes), add rate-limit backoff in the
harness, and log per-claim call counts from the start.

---

## 7. Build plan (recommended order — de-risk before integrating)

**Phase 1 — Data & the ML piece (isolated, do first):**
Clean data, engineer features, split. Train logistic regression (baseline) and XGBoost with class
weights; tune the decision threshold and the Fraud Agent's uncertain band on validation. Get SHAP
working on a single prediction. *Optional if time permits:* random forest, SMOTE vs. class-weight
comparison. Checkpoint: is the classifier good enough to gate a decision, or just a soft signal?
Decide before moving on.

> **Phase 1 results (done):** `src/ml/prepare_data.py`, `src/ml/train_classifier.py`,
> `src/ml/explain.py`. Selected model: logistic regression (class-weighted, C=1.0).
> Val: precision 0.80, recall 0.87, F1 0.83, PR-AUC 0.74; XGBoost did not beat it
> (PR-AUC 0.65), and 5-fold train CV showed the two tied. Six high-cardinality fields
> (`auto_model`, `auto_make`, `incident_city`, `insured_occupation`, `incident_state`,
> `policy_state`) are excluded from the model (noise, nonsensical SHAP reasons) but kept
> in the claim record. Threshold 0.599; uncertain band 0.24–0.80 (≥95% of val fraud
> scores ≥ low; ≥90% of claims ≥ high are fraud), ~29% of val claims. Checkpoint
> decision: the classifier is a **strong signal, not a gate**: about 1 in 5 flagged claims is
> a false positive. Data quirks: `authorities_contacted` "None" renamed to
> `none_contacted`; 1 claim has a policy bound after the incident date (an Intake red flag).

**Phase 2 — Tools, tested standalone:**
Every tool (field validator, limits checker, deviation tool, classifier wrapper, SHAP wrapper,
similar-claims lookup, policy retrieval) should return a correct answer when called directly in
Python, before any LLM touches it. Write the policy rules document and claim narratives here too.

> **Phase 2 results (done):** policy in `policy/policy_rules.md` (rule IDs DEF/COV/LIM/DOC/DEC,
> numbers mirrored in `policy/limits.json`). Tools in `src/tools/`, all exposed via
> `src/tools/registry.py` (`TOOLS`, `tool_spec`, `execute_tool`: schema-validated, never
> raises). Tools take `claim_id`; `claim_store.get_claim` strips `fraud_reported`. Tool names:
> `validate_fields`, `lookup_reference`, `check_limits`, `search_policy`,
> `typical_range_deviation`, `find_similar_claims`, `score_fraud`, `explain_fraud_score`,
> `find_similar_fraud_cases`. Narratives: `src/tools/narrative.py` (template, no LLM).
> Policy design note: dataset fields are generated independently (e.g. 98% of
> `property_damage = NO` claims have a property claim), so DEF-2 defines `bodily_injuries` /
> `property_damage` as third-party fields, which stops agents from flagging nearly every claim.
> Sub-limits calibrated on train amount distributions (not labels): vehicle ACV cap exceeded by
> ~13%, medical sub-limit by ~11%. Test split: 24% of claims outside some limit; fraud
> bands 83 low / 40 uncertain / 27 high. `pytest tests`: 27 passed.

**Phase 3 — Single agents, no orchestration yet:**
Build each agent (Intake, Policy, Damage, Fraud, Supervisor) callable in isolation on a test
claim. Confirm sensible tool choices and clean structured JSON output (matching the common
contract) before wiring anything together.

> **Phase 3 results (done):** model `gemini-3.8-flash` (set by `LLM_MODEL` in `.env`).
> `src/agents/llm.py` is the only provider-specific module: forced function calling,
> final output via a `submit_report` tool whose schema is the agent's output schema,
> jsonschema validation with one retry, the harness records tool calls itself, disk cache
> in `.cache/llm` (`LLM_CACHE=0` to disable), 429 backoff. Prompts in `src/agents/prompts.py`,
> schemas in `src/agents/schemas.py`, agents in `src/agents/agents.py`
> (`run_intake/policy/damage/fraud/supervisor`, each with an optional `context` for
> challenges and rework). Try one claim: `python -m src.agents.try_agents C0113`.
> Development uses VAL claims only. Observed cost: ~14 LLM calls, ~40-50k tokens,
> ~2.5-3 min per claim (sequential). Added policy DEF-4 (make/model/year not verified,
> because the dataset pairs them randomly) and made DOC-4 a routine step, since both
> artifacts were pushing easy claims into "investigate".

**Phase 4 — Orchestration:**
Wire Intake → Policy → Damage → Fraud (sequential) → Supervisor. Add challenge-round logic
(cap = 1 first) and rework requests after the basic sequential flow works, not before. Unit-test
every routing function. Parallel execution of Policy/Damage/Fraud is a stretch goal, not required.

> **Phase 4 results (done):** `src/harness/routing.py` (pure routing rules),
> `src/harness/graph.py` (LangGraph: intake → policy/damage/fraud (parallel by default,
> `PARALLEL_SPECIALISTS`) → check_conflicts ⇄ challenge → supervisor ⇄ rework → finalize /
> escalate / sent_back), `src/harness/run.py` (CLI; one JSON trace per claim in `runs/<timestamp>/`
> with every agent run, tool call, route decision, challenge outcome and cost totals).
> Run: `python -m src.harness.run C0113 C0219`. Tests: `tests/test_routing.py` and
> `tests/test_graph.py` (fake agents, every path); 57 tests in total.
> **Design changes from §3/§5, decided while building:**
> 1. *Challenge responses.* When challenged, an agent must answer `revised`, `held_conflict` or
>    `held_compatible`. Specialists judge different areas, so "covered" (Policy ok) and "inflated"
>    (Damage concern) can both be true. Only pairs still in `held_conflict` after the cap count as
>    unresolved and escalate; `held_compatible` pairs are settled and not re-challenged.
> 2. *Escalation signals* (replacing "uncertain band and verdicts not unanimous", which would
>    escalate most claims): an agent produced no valid report; unresolved conflict after the cap;
>    approval despite a Fraud concern or a Policy reject; rejection with no coverage ground and no
>    high fraud score; a rework request repeated for the same agent; and, as an extra reason only,
>    the Supervisor's own recommendation.
> 3. A high fraud score (> band high) pairs Fraud with any agent that said `ok`, at any confidence.
> First real runs (val C0245, C0219, C0113, C0458, C0120): two challenge rounds triggered, and both
> ended `held_compatible` with genuine re-checks, so no verdict changed. A challenge round costs
> ~22 LLM calls / ~70k tokens per claim, against ~13–15 / ~40k without one. **Phase 5 should
> include a with/without-challenge ablation** to show whether that cost is worth it.
> Parallel specialists: ~100 s per claim without a challenge, against ~150–180 s sequential.

**Phase 5 — Evaluation + ablation study** (see §8) — run once the full system is stable.

> **Phase 5 results (done, 2026-11-28):** `src/eval/evaluate.py` (resumable runners + report),
> `src/eval/metrics.py`, `src/eval/figures.py`; notebook `notebooks/evaluation.ipynb`; outputs in
> `results/` (`metrics.json`, `per_claim.csv`, `classifier.json`, `figures/`, `examples/`,
> `explanation_scoring.csv`). Sample: 60 stratified **test** claims (15 fraud); consistency on 10 of
> them × 3 runs (one cached + two uncached). Paid Gemini key; whole evaluation ≈ $4.
>
> | System | n | Precision | Recall | F1 | Honest flagged |
> |---|---|---|---|---|---|
> | Classifier alone (same 60) | 60 | 0.69 | 0.73 | **0.71** | 11% |
> | Classifier alone (all 150 test) | 150 | 0.63 | 0.65 | 0.64 | 12% |
> | Single prompt | 51 | 0.25 | 0.83 | 0.39 | 77% |
> | Multi-agent, full | 60 | 0.33 | 0.87 | 0.48 | 58% |
> | Multi-agent, no challenge | 60 | 0.33 | 0.87 | 0.48 | 58% |
>
> - **Over-cautious.** 39 of 60 sent to investigate (13/15 fraud caught, 26/45 honest flagged); 0 rejects,
>   0 escalations. Diagnosis made after seeing test results (not used to tune anything): the Supervisor
>   acts as an OR gate (any specialist `concern` → investigate; all 21 all-`ok` claims approved). Policy
>   raised a concern on 16 of the 26 false alarms, often DOC-1 late filing, whose dates are synthetic
>   and label-independent. "investigate" mixes *suspected fraud* and *documents needed*; future work:
>   split the outcome.
> - **Team beats single prompt (F1 0.48 vs 0.39) but not the classifier (0.71).**
> - **Challenge rounds: no effect.** They ran on 35 claims, and all 70 disagreements ended
>   `held_compatible` with 0 verdict changes. The final decision was identical on 60/60 without
>   challenges, and challenges cost 31% of all tokens. A better trigger would be contradictory claims
>   about the same fact, not different verdicts from different specialties.
> - **Tool choice:** Fraud evidence rule met 60/60 (1/2/3 tools by band); Damage conditional lookup 97%;
>   Intake ≤2 lookups always; 702 tool calls, 0 failed.
> - **Reliability:** 0 invalid model outputs in 407 agent runs. Infrastructure failures were reported as
>   server failures and **not re-run** (team decision; the project hit its monthly spending cap):
>   9/60 single-prompt calls (504 timeout / 429 spend cap) and 5 consistency runs. One connection failure
>   (C0294 Intake) came from a client race; the Supervisor's rework recovered the report.
> - **Consistency:** 7/10 identical across all runs; every difference is a server-failure escalation.
>   Excluding those runs, 8/8 were identical.
> - **Cost:** 17.8 LLM calls, 54k tokens, ≈ $0.045 and ≈ 130 s (median, 5 in parallel) per claim;
>   about 10× the single prompt.
> - **Fixed during the run:** Gemini request timeout (120 s) and retry on timeouts, 504 added to
>   retried errors, thread-safe client creation (`src/agents/llm.py`). Metrics split failures into
>   server / connection / model.
> - **Pending (team):** both members score `results/explanation_scoring.csv` (12 explanations, 1–5).
> - Worked examples in the notebook: C0183 (fraud caught, challenge round), C0008 (DOC-1 false alarm),
>   C0294 (crash recovered by rework, but a missed fraud: every signal looked clean).

> **Version 2: false-alarm fix (started after Phase 5; the team chose this over leaving it as future work).**
> This was motivated by the v1 *test* diagnosis, so it is reported as a post-hoc change, with v1 kept as
> the clean result. `SYSTEM_VERSION=v1|v2` (default v2, `src/paths.py`) selects the version. v1 reproduces
> Phase 5 exactly (verified: cached re-run, 0 tokens, same decisions).
> - **Policy DEC-1 (v2):** new outcome **request documents**: a covered claim with no fraud indicators
>   whose payment waits for a DOC-1/2/3 document. Exceeding a limit (LIM-1 to LIM-3) means "pay up to the
>   limit", not "investigate". v1 policy is archived at `policy/archive/policy_rules_v1.md`.
> - **Supervisor v2:** four decisions (`SUPERVISOR_V2` schema, optional `documents_requested`); reads
>   specialist evidence, not only verdicts.
> - **Fraud agent v2:** explicit verdict rule. `concern` only if the score ≥ the decision threshold, or the
>   score is uncertain AND corroborated (≥3 of 5 similar past cases were fraud, or an Intake red flag
>   pointing to fraud).
> - **Routing:** `request_documents` counts as a payment decision, so with a Fraud concern it escalates.
>   **Metrics:** `request_documents` → no fraud flag.
> - Single-prompt baseline stays v1 (fixed baseline).
> - **Protocol:** develop on a 40-claim VAL sample (`eval_sample_val.csv`, 10 fraud). Run v1 and v2 there
>   (cap 0) and compare (`evaluate compare`). Adjust on VAL only. Then **one** v2 run on the 60 test
>   claims (cap 1, compared with v1 `full`). Est. cost ≈ $3.4.
> - **Results (done 2026-11-28).** Cost ≈ $3.5 (val ≈ $1.9, test ≈ $1.6).
>
>   | | Precision | Recall | F1 | Honest flagged | Decisions |
>   |---|---|---|---|---|---|
>   | VAL v1 (40, cap 0) | 0.40 | 1.00 | 0.57 | 50% | 25 inv / 15 appr |
>   | VAL v2 (40, cap 0) | 0.56 | 1.00 | 0.71 | 27% | 17 inv / 5 docs / 17 appr / 1 rej |
>   | TEST v1 (60, cap 1) | 0.33 | 0.87 | 0.48 | 58% | 39 inv / 21 appr |
>   | TEST v2 (60, cap 1) | 0.42 | 0.73 | 0.54 | 33% | 26 inv / 6 docs / 28 appr |
>
>   - VAL: 8 claims changed, all in the right direction; no further tuning.
>   - On test, false alarms fell from 26 to 15, and 2 more frauds were missed. C0460 (score 0.13) had been
>     caught in v1 only via an unrelated policy concern; C0729 (score 0.593, just under the threshold, 2/5
>     similar cases fraud) is ok by rule, and the classifier misses it too.
>   - v2 still trails the classifier (0.71), and its flags match the classifier's on 50/60 claims.
>   - Remaining 15 false alarms, by trigger: Damage "inflated" 7, classifier false positive 5, uncertain
>     score + corroboration 2, policy review rule 1. Next idea (not done): calibrate the Damage agent on VAL.
>   - First challenge round that changed a decision: C0431, where Fraud revised to ok after Policy cited
>     DOC-4 (correct approve).
>   - 0 failed runs, Fraud rule 60/60, 17.4 vs 17.8 LLM calls per claim. A VAL outage (two v1 claims, 20 min
>     ReadTimeouts) was re-run after it ended.
>   - Notebook section 10 covers all of this. Traces are in `runs/eval/{val_v1,val_v2,test_v2}`, and
>     comparisons in `results/compare_*.json`.

**Phase 6 — Streamlit UI + final report** — build against real agent traces from a working
pipeline, not placeholders.

> **Phase 6a results (UI, done 2026-11-28):** `app/streamlit_app.py` with four pages:
> - **Watch a claim review** replays saved traces from `results/traces/`, with no API calls. It shows
>   an animated Graphviz flow of the path the claim took (verdict colors plus icons, challenge pairs,
>   untaken paths greyed), a replay slider and Play button, the step-by-step story, a timeline of agents
>   running in parallel, per-agent tool calls/evidence, the challenge table, the claim record (label
>   stripped) and the raw trace.
> - **Run a live review** streams steps as each agent finishes (`review_claim(on_events=...)` uses
>   `graph.stream`) and requires a cost checkbox.
> - **Evaluation results** and **How the system works** (architecture diagram).
>
> Helpers live in `src/ui/trace_view.py` (pure, tested). Tests: `tests/test_trace_view.py` (6),
> `tests/test_app.py` (7, Streamlit AppTest, including a live run with fake agents); 85 tests in total.
> Checked visually in Chrome. The `README.md` covers setup, the app, results and layout.
> **Simplified (user request):** two pages. *Review a claim* walks through four steps: choose a claim, read
> its narrative, **Run the agents** (an animated replay of a saved v2 run, or live with Gemini), and the
> result (decision banner, five agent cards with "changed from", the Supervisor's reason, and a fold-out
> with each agent's findings). *Results* shows 3 KPIs, a chart and a table. The timeline, challenge
> table, raw trace and architecture page were removed. `CLAIM_APP_STEP_DELAY` sets the replay speed.
> **Plain-language findings (`src/ui/plain.py`).** The "what each agent did" section is written for anyone. Each
> agent's conclusion comes from its report. Supporting facts come from re-running the same deterministic tools
> (amount payable after the deductible and limits, filing delay, usual amount range, fraud score out of 100,
> main risk factors in everyday words, and similar past cases). Intake's free-text red flags are mapped to
> fixed sentences. Each agent also lists the tools it used, in everyday names (e.g. "Fraud-risk model",
> "Payment calculator"). **Why** is now `plain_why()`: two or three sentences built from the agents' verdicts and
> tool facts (amount payable, documents needed, risk out of 100, plain escalation reasons). The Supervisor's original
> note sits in a collapsed section. Rule IDs, SHAP and tool names never appear (enforced by `tests/test_plain.py`).
> 112 tests.
>
> **Agent-level metrics (`src/eval/agent_metrics.py`, in `metrics.json` → `agent_quality`, shown on the Results page)**
> (v1 → v2):
> - **Reliability:** 0 broken reports (407 / 393 agent runs) and 0 of 702 / 697 tool calls failed.
> - **Fraud agent alone:** F1 0.60 → 0.67 (v2: 11 of 15 fraud caught, 7 false alarms). The whole team reaches
>   0.54, so the other agents' concerns mostly add false alarms on this data.
> - **Explanation accuracy:** every dollar amount, percentage and score in the Supervisor's explanation is
>   checked against the claim record, tool results and policy limits (plus claimed-vs-reference arithmetic).
>   v1: 99.2% of 368 numbers, 59/60 explanations fully correct. v2: 100% of 394, 60/60. On random fake
>   numbers the checker wrongly accepts 1% of amounts and scores and 11% of percentages.
> - 117 tests.
> **Phase 6b (final report) is pending.**

**Suggested division of labor (2-person team):** one person owns the ML side (classifier,
features, SHAP, evaluation metrics), the other owns agents/orchestration (prompts, LangGraph,
tools, UI). Integration point to pair on: Phase 2, where the classifier becomes a tool the
Fraud Agent calls.

---

## 8. Evaluation criteria

**Sample sizes (to fit free-tier API limits):**
- Classifier-alone baseline: full test split (~150 claims) — no LLM cost.
- Full multi-agent system and single-LLM-prompt baseline: a **stratified subsample of 50–60 test
  claims**, preserving the fraud ratio. Same subsample for both, and report classifier-alone on
  that subsample too so the three are directly comparable.
- Run-to-run consistency: **~10 claims × 3 runs**, cache disabled.

**Decision-to-label mapping** (for agreement scoring):
- `reject` or `investigate further` → predicted fraud flag = Y
- `approve` → predicted fraud flag = N
- `escalated to human` → reported separately (escalation rate, and fraud ratio among escalated
  claims); excluded from agreement rate, with the exclusion count stated.

**Metrics:**
- **Fraud classifier:** precision, recall, F1, PR-AUC on test set; beat the logistic-regression baseline.
- **Final decisions:** agreement rate with `fraud_reported` under the mapping above; false-negative vs. false-positive rate on investigation flags.
- **Does multi-agent help?** Ablation: single LLM prompt vs. classifier-alone vs. full multi-agent system. Given §2, classifier-alone may match or beat the full system on raw agreement — report honestly, and evaluate the system's added value on: explanation quality, whether escalated claims are disproportionately the genuinely ambiguous ones, and policy/limit issues caught that the classifier cannot detect.
- **Tool choice quality:** did tool selection actually vary across claims as described in §3 (Policy table, Fraud evidence policy, Damage conditional lookup); failed/malformed tool calls; skipped checks. Hand-review a trace sample.
- **Agent collaboration:** how often challenge rounds changed a decision (and for the better); whether the round cap was ever hit; same for Supervisor rework requests.
- **Explanation quality:** both team members score a sample of explanations 1–5 for clarity/correctness/evidence use; target average ≥4.
- **Reliability:** rate of broken/invalid agent output; consistency across repeated runs of the same claim.
- **Efficiency:** average time, LLM call count, and token cost per claim (reported for information, not graded against a target).

---

## 9. Deliverables

1. Working multi-agent system — code on GitHub + README explaining how to run it.
2. Trained fraud classifier, processed data splits, policy rules document, tool definitions.
3. Streamlit page showing the claim, each agent's findings/tool calls, challenge rounds, and final decision + explanation.
4. Evaluation notebook: results, ablation comparison, a few worked examples with full agent traces.
5. Final report: design, implementation, results, limitations, future work.

---

## 10. Hard guardrails (do not relax these during implementation)

- The Fraud Agent never sees the true `fraud_reported` label at inference/decision time.
- Claim narratives are generated without reading or being conditioned on `fraud_reported`.
- The challenge-round loop is capped in code, unconditionally, at a hard maximum of 2 rounds.
- Escalation is driven by harness-computed hard signals (§3 Supervisor); the Supervisor cannot
  override an escalation into an auto-decision.
- The similar-claims index, typical-range statistics, and all fitted preprocessing are built from
  the training split only — no test-set leakage.
