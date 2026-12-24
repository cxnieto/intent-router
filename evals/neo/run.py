"""Trains the router with NEO's phrases and writes what it decides for each test phrase.

NEO compares these decisions with its rules (evals/routing.py in cxnieto/neo).
"""

import json
import platform
import time
from pathlib import Path

from intent_router import Router
from intent_router.embed import E5
from intent_router.router import read

HERE = Path(__file__).parent


def main() -> None:
    router = Router.train(read(HERE / "train.jsonl"), embed=E5())
    out = {"machine": platform.processor() or platform.machine(), "cv_accuracy": router.cv_accuracy}
    out["threshold"] = router.threshold
    for name in ("test", "bench"):
        rows, decisions, ms = read(HERE / f"{name}.jsonl"), [], []
        router.route(rows[0]["text"])
        for row in rows:
            start = time.perf_counter()
            d = router.route(row["text"])
            ms.append((time.perf_counter() - start) * 1000)
            decisions.append(
                {**row, "got": d.intent, "confidence": round(float(d.confidence), 4), "to_llm": bool(d.to_llm)}
            )
        out[name] = {"p50_ms": round(sorted(ms)[len(ms) // 2], 1), "decisions": decisions}
    (HERE / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
