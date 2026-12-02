from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
POLICY = ROOT / "policy"


def system_version() -> str:
    """SYSTEM_VERSION=v1 reproduces the Phase 5 system (decisions approve/investigate/reject);
    v2 (default) adds `request_documents` and a stricter Fraud-agent verdict rule."""
    import os
    v = os.getenv("SYSTEM_VERSION", "v2")
    if v not in ("v1", "v2"):
        raise ValueError(f"SYSTEM_VERSION must be v1 or v2, got {v!r}")
    return v


def policy_file() -> Path:
    return POLICY / "archive" / "policy_rules_v1.md" if system_version() == "v1" else POLICY / "policy_rules.md"
