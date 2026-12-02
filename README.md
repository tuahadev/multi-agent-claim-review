# Multi-Agent Insurance Claim Review System

Agentic AI course project, FAST-NUCES Karachi.
Team: Farrukh Imran (23K-0776), Syed Tuaha Ahmed (23K-0713).

Five LLM agents (Intake, Policy, Damage, Fraud, Supervisor) review an auto-insurance claim. Each agent
has its own tools: field validation, policy search (RAG), limit checks, damage benchmarks, an ML fraud
model with SHAP explanations, and similar-case lookup. When specialists disagree they challenge each
other. The Supervisor can send an agent back for rework. The system recommends **approve**, **request
documents**, **investigate** or **reject**, and escalates to a human when hard safety signals fire.

![Evaluation results](results/figures/quality_by_system.png)

## Quick start

Windows, Python 3.13. Run everything from the repo root.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
copy .env.example .env          # then put your Gemini API key in .env
```

**Watch the agents work (no API key needed, no cost):**

Double-click **`start_app.bat`**, or run:

```bash
.venv/Scripts/streamlit run app/streamlit_app.py
```

The app opens at http://localhost:8501 and has two pages:

- **Review a claim:** (1) choose a claim, (2) read its narrative, (3) press **Run the agents** and watch
  the flow diagram fill in step by step, (4) see the decision, each agent's verdict and the Supervisor's
  explanation. Claims marked "saved run available" replay a stored run for free; any claim can be run
  **live** with Gemini (about $0.05, 2-3 minutes).
- **Results:** headline numbers and charts from the evaluation.

Good claims to start with: **C0431** (a challenge round made the Fraud agent change its mind) and **C0008**
(late filing → request documents).

## Other commands

```bash
.venv/Scripts/python -m pytest tests -q -p no:cacheprovider -W ignore        # 85 tests, no API calls
PYTHONIOENCODING=utf-8 .venv/Scripts/python -m src.harness.run C0113 C0219     # full system from the CLI
PYTHONIOENCODING=utf-8 .venv/Scripts/python -m src.eval.evaluate report        # recompute metrics, no API calls

# rebuild data and model from data/raw/insurance_claims.csv
.venv/Scripts/python src/ml/prepare_data.py
.venv/Scripts/python src/ml/train_classifier.py
```

`.env` settings: `GEMINI_API_KEY`, `LLM_MODEL` (gemini-3.8-flash), `CHALLENGE_ROUNDS` (default 1, hard
max 2), `PARALLEL_SPECIALISTS` (1), and `SYSTEM_VERSION` (`v2` default; `v1` = the system as first evaluated).

## Results (60 held-out test claims, 15 fraud)

| System | Precision | Recall | F1 | Honest claims wrongly flagged |
|---|---|---|---|---|
| Classifier alone | 0.69 | 0.73 | **0.71** | 11% |
| Single LLM prompt | 0.25 | 0.83 | 0.39 | 77% |
| Multi-agent v1 | 0.33 | 0.87 | 0.48 | 58% |
| Multi-agent v2 | 0.42 | 0.73 | 0.54 | 33% |

- The agent team beats a single prompt but not the plain classifier on this synthetic dataset.
- v2 added the *request documents* decision and a stricter fraud rule. It was developed on validation claims
  (F1 0.57 → 0.71 there) and cut false alarms from 26 to 15 on test.
- Agents followed their tool rules (Fraud evidence rule 60/60). The model never produced an invalid
  report; every failure was an API or network problem, handled by retries or escalation.
- Challenge rounds changed one decision in total (C0431, correctly), at about 31% of the token cost.

Full analysis with worked examples: [notebooks/evaluation.ipynb](notebooks/evaluation.ipynb).
Design and per-phase notes: [PROJECT_SPEC.md](PROJECT_SPEC.md).

## Repository layout

```
app/streamlit_app.py      Streamlit UI
src/agents/               LLM wrapper (Gemini), prompts, output schemas, the five agents
src/harness/              LangGraph orchestration: routing rules, graph, CLI runner
src/tools/                agent tools (one module each) + registry
src/ml/                   data preparation, fraud classifier, SHAP explanations
src/eval/                 evaluation runner, metrics, charts
src/ui/                   trace → flow diagram / steps / agent summary (used by the app)
policy/                   policy rules (v2) + limits; policy/archive/ holds v1
data/                     raw CSV, processed splits, evaluation samples
models/                   trained classifier + threshold config
results/                  metrics, charts, per-claim table, saved traces for the app
notebooks/evaluation.ipynb
tests/                    85 tests (fake LLM / fake agents, no API calls)
```

## Guardrails

- No agent or tool sees the fraud label of the claim under review.
- Everything fitted or indexed uses the training split only.
- Development used validation claims only; the test claims were used for the final evaluation (and one
  documented v2 run).
- Challenge rounds are capped in code. Escalation comes from rules computed by the harness, not from the
  LLM's own confidence.
