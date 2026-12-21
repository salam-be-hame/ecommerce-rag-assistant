"""Run evaluate_retrieval(vectorstore) in your NovaShop notebook."""
import json
from pathlib import Path
from statistics import mean


def section_key(metadata):
    """Match both Windows and Linux paths. Keep Persian half-spaces."""
    source = str(metadata.get("source", "")).replace("\\", "/").split("/")[-1]
    section = " ".join((metadata.get("section") or "").split())
    return source, section


def evaluate_retrieval(vectorstore, path="data/evaluation/evaluation.json", k=3):
    """Score the first k chunks against the annotated (file, section) pairs."""
    if k < 1:
        raise ValueError("k must be positive")
    dataset = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    rows = []
    for item in dataset:
        if not item["answerable"]:
            continue

        expected = {section_key(e) for e in item["evidence"]}
        if not expected or any(not all(pair) for pair in expected):
            raise ValueError(f"Missing evidence for question {item['id']}")

        docs = vectorstore.similarity_search(item["question"], k=k)
        ranked = [section_key(doc.metadata) for doc in docs[:k]]
        found = expected.intersection(ranked)
        first_rank = next((i for i, key in enumerate(ranked, 1) if key in expected), None)

        rows.append({
            "id": item["id"],
            "question": item["question"],
            "hit": int(bool(found)),
            "recall": len(found) / len(expected),
            "rr": 1 / first_rank if first_rank else 0,
            "first_rank": first_rank,
            "missing": sorted(expected - found),
            "retrieved": ranked,
        })

    if not rows:
        raise ValueError("No answerable questions")
    scores = {
        f"Hit Rate@{k}": mean(r["hit"] for r in rows),
        f"Recall@{k}": mean(r["recall"] for r in rows),
        f"MRR@{k}": mean(r["rr"] for r in rows),
    }
    print(f"Evaluated: {len(rows)} | Skipped: {len(dataset) - len(rows)}")
    for metric, value in scores.items():
        print(f"{metric}: {value:.4f}")
    print("No match:", [r["id"] for r in rows if not r["hit"]])
    print("Partial:", [r["id"] for r in rows if 0 < r["recall"] < 1])
    return scores, rows