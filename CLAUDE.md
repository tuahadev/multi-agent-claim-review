# Multi-Agent Insurance Claim Review System

Agentic AI course project (FAST-NUCES Karachi, 2-person team). Five LLM agents (Intake,
Policy, Damage, Fraud, Supervisor) review an insurance claim with their own tools, challenge
each other, and recommend approve / request documents / investigate / reject, escalating to a human
when unsure.

**Full design, decisions and per-phase results: [PROJECT_SPEC.md](PROJECT_SPEC.md). Read it
before changing behavior.** Keep its "Phase N results" notes updated when a phase finishes.

## Status

- Phase 1 (data + fraud classifier): done
- Phase 2 (tools + policy document, tested standalone): done
- Phase 3 (single agents, no orchestration): done
- Phase 4 (LangGraph orchestration: routing, challenge rounds, rework, escalation, logging): done
- Phase 5 (evaluation + ablation on 60 test claims): done. Results in `results/`, notebook
  `notebooks/evaluation.ipynb`, summary in PROJECT_SPEC Phase 5 notes
- Version 2 (false-alarm fix, see PROJECT_SPEC "Version 2"): done. Test F1 0.48 -> 0.54, false alarms
  26 -> 15; notebook section 10
- Phase 6a (Streamlit UI + README): done. Simplified to 2 pages after user feedback (see Layout)
- **Phase 6b (final report): next.** Ask first whether the course gives a template / required sections.
  Pending from the team: both members score `results/explanation_scoring.csv` (12 explanations, 1-5)
- Optional idea offered, not built: "create your own claim" form in the app

## Commands

Windows, Python 3.13, virtualenv in `.venv`. Run everything from the repo root as modules.

```bash
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python src/ml/prepare_data.py          # raw CSV -> data/processed/{claims_clean,train,val,test}.csv
.venv/Scripts/python src/ml/train_classifier.py      # -> models/fraud_model.joblib + fraud_config.json
.venv/Scripts/python -m pytest tests -q -p no:cacheprovider -W ignore   # 112 tests, no API calls
PYTHONIOENCODING=utf-8 .venv/Scripts/python -m src.harness.run C0113 C0219    # full system; traces -> runs/<timestamp>/
PYTHONIOENCODING=utf-8 .venv/Scripts/python -m src.agents.try_agents C0113    # agents alone, no orchestration
PYTHONIOENCODING=utf-8 .venv/Scripts/python -m src.eval.evaluate report       # metrics -> results/ (no API calls)
.venv/Scripts/streamlit run app/streamlit_app.py                               # UI (replay needs no key); or double-click start_app.bat
```

`.env` (git-ignored) holds `GEMINI_API_KEY`, `LLM_MODEL` (currently `gemini-3.8-flash`),
`CHALLENGE_ROUNDS` (1; code clamps to a hard max of 2), `PARALLEL_SPECIALISTS` (1) and optional
`SYSTEM_VERSION` (`v2` default; `v1` = the Phase 5 system, with v1 policy archived in `policy/archive/`).
`.env.example` is the template. Never print or log the key.

## Layout

- `src/ml/`: `prepare_data.py`, `train_classifier.py`, `explain.py` (SHAP)
- `src/tools/`: one module per tool; `registry.py` exposes `TOOLS`, `tool_spec`, `execute_tool`;
  `claim_store.py` is the only way to load a claim; `narrative.py` makes template claim text
- `src/agents/`: `llm.py` (the only Gemini-specific file), `prompts.py`, `schemas.py`, `agents.py`
- `src/eval/`: `evaluate.py` (resumable runners: sample/classifier/single/system/consistency/report;
  traces in `runs/eval/<tag>/`), `metrics.py` (pure metric functions), `figures.py` (charts)
- `app/streamlit_app.py`: UI, 2 pages. **Review a claim**: 1 choose claim → 2 narrative → 3 Run the agents
  (saved replay of a v2 run from `results/traces/`, free; or live with Gemini) → 4 result: decision banner,
  five agent cards, plain "Why", flow diagram, and "What each agent did, in plain words" with each agent's
  tools by **real name** (`score_fraud`, ...) plus a one-line plain description. **Results**: KPIs, 3 agent
  metrics (reliability, Fraud agent alone, explanation accuracy from `src/eval/agent_metrics.py`), chart, table.
  Theme in `.streamlit/config.toml`; card styles in the `CSS` block at the top of the app.
- `src/ui/trace_view.py`: pure trace → steps / Graphviz DOT flow / agent summary / timeline (tested)
- `src/ui/plain.py`: `plain_findings` (per agent: plain headline + facts + `tools`), `plain_why`, `TOOL_PLAIN`.
  Built from agent verdicts + re-running deterministic tools (no LLM). Findings and Why must stay free of
  rule IDs / SHAP / tool jargon (`tests/test_plain.py`); the tools list intentionally shows real tool names
- `src/harness/`: `routing.py` (pure routing rules, all decisions), `graph.py` (LangGraph wiring;
  `AGENTS` dict is the seam tests patch), `run.py` (CLI + JSON trace per claim)
- `policy/policy_rules.md` (rule IDs like `LIM-2`, `DOC-3`) and `policy/limits.json` (its numbers)
- `tests/`: tools, policy retrieval, agent loop (fake LLM), routing rules, whole graph (fake agents),
  metrics, versions, UI helpers, plain text, Streamlit AppTest (incl. live run with fake agents)

## Hard guardrails (never relax)

- No agent or tool sees `fraud_reported` for the claim under review. `claim_store.get_claim`
  strips it; similar-fraud-case lookup shows labels of *other training* claims and excludes the
  query claim.
- Everything fitted or indexed (encoders, typical ranges, similarity indexes) uses the
  **train split only**.
- **Develop and tune on VAL claims only.** The test split is for the final evaluation.
- Challenge rounds are capped in code (hard max 2). Escalation comes from harness-computed
  signals, not the LLM's self-reported confidence.
- Narratives never read the label.

## Conventions and gotchas

- Read CSVs with `keep_default_na=False` (the data uses literal strings; "None" was renamed
  `none_contacted`, and `?` became `unknown`).
- Tools take a `claim_id` (pattern `C0000`), never a raw claim dict from the LLM.
  `execute_tool` validates args with jsonschema and returns `{"ok", "result"|"error"}`; it never raises.
- Agents finish by calling `submit_report` (schema = their output schema). Function calling is
  forced (mode ANY). Tool calls are recorded by the harness, not self-reported.
- `policy_rules.md` and `limits.json` must agree. After editing the policy, rerun
  `tests/test_policy_rag.py`.
- Dataset is synthetic and its fields are generated independently. Rules DEF-2 and DEF-4 exist so
  agents don't flag random field combinations (0 injuries with an injury claim, a "1999 BMW X6").
  Keep this in mind before adding consistency checks.
- Classifier: logistic regression (XGBoost tied, not better). Six high-cardinality fields are
  excluded from the model but kept in the claim record. Uncertain band 0.24–0.80.
- LLM responses are cached in `.cache/llm/` (`LLM_CACHE=0` to disable, e.g. for consistency
  runs). Cost: ~18 LLM calls, ~54k tokens, ~$0.045 and ~2 min per claim (cap 1). Money, not quota,
  limits evaluation size.
- Routing logic belongs in `routing.py` as pure functions with tests, never inside graph nodes.
  Challenged agents answer `revised` / `held_conflict` / `held_compatible`; only `held_conflict`
  left open after the cap escalates (see PROJECT_SPEC Phase 4 notes for the full escalation list).
- Windows console: set `PYTHONIOENCODING=utf-8` when printing agent output.
- Gemini key is paid (about $0.05 per full claim). Always pass `--max-tokens` to evaluation runs. The project
  hit its monthly spend cap at the end of Phase 5 (the user later raised it); 429 "spending cap" errors mean wait or raise the cap.
- `llm.py`: one shared client (locked), 120 s request timeout, retries on 429/5xx/timeouts. Metrics
  classify failures as server / connection / model (`metrics.failure_kind`); only "model" counts against agents.
- `results/traces/` is refreshed by `evaluate report` (runs/ is git-ignored); the app falls back to `runs/eval/`.
  `CLAIM_APP_START_PAGE` (page_review / page_results) and `CLAIM_APP_STEP_DELAY` (replay speed) are for tests.
- Tests must never write to or delete anything under `runs/` (user data). Use `tmp_path`; the app's live
  output folder is set by `CLAIM_APP_RUNS_DIR` (default `runs/ui`). An earlier test deleted `runs/ui`;
  the user's C0563 run was rebuilt from the LLM cache with API calls blocked.
- A running Streamlit server can keep an old version of `src/` modules in memory (ImportError after
  adding a function). Restart the server after changing anything under `src/`.
- Test results are final. Never tune prompts or rules on test claims (see PROJECT_SPEC Phase 5 diagnosis).
  v2 is developed on the VAL sample (`evaluate ... --split val`) and run on test once.
- Decisions: v1 approve/investigate/reject; v2 adds `request_documents` (payment on hold for paperwork,
  not a fraud flag). Prompts/schemas for v2 are `FRAUD_V2`, `SUPERVISOR_V2`; agents pick by `system_version()`.
