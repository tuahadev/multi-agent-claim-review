"""Policy rules retrieval tool: vector search (FAISS) over policy/policy_rules.md.

Each "## RULE-ID Title" section of the policy is one chunk, so a hit is always one whole
rule with its ID, which agents can cite. Embeddings: all-MiniLM-L6-v2, normalised, so
inner product = cosine similarity.
"""
import os
import re
from functools import lru_cache

import faiss
import numpy as np

from src.paths import policy_file

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")


def load_rules(path=None) -> list[dict]:
    text = (path or policy_file()).read_text(encoding="utf-8")
    rules = []
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        header, _, body = block.partition("\n")
        rule_id, _, title = header.strip().partition(" ")
        body = body.split("\n---")[0].strip()
        rules.append({"rule_id": rule_id, "title": title, "text": body})
    return rules


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


@lru_cache(maxsize=2)
def _index_for(path):
    model = _model()
    rules = load_rules(path)
    vecs = model.encode([f"{r['title']}. {r['text']}" for r in rules], normalize_embeddings=True)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(np.asarray(vecs, dtype="float32"))
    return model, index, rules


def _index():
    return _index_for(policy_file())   # one index per policy version (SYSTEM_VERSION)


def search_policy(query: str, k: int = 3) -> dict:
    model, index, rules = _index()
    q = model.encode([query], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q, min(k, len(rules)))
    return {
        "query": query,
        "results": [{**rules[i], "score": round(float(s), 3)} for s, i in zip(scores[0], ids[0])],
    }
