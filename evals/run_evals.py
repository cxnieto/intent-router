"""Trains on data/train.jsonl and measures on phrases it has never seen: python evals/run_evals.py"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from intent_router.classifier import calibration_error
from intent_router.embed import E5
from intent_router.router import OTHER, Decision, Router, read

ROOT = Path(__file__).parent
DATA = ROOT.parent / "data"
MIN_RIGHT, MAX_WRONG = 0.35, 0.05


def score(rows: list[dict], decisions: list[Decision]) -> dict:
    """right: commands done without the LLM. wrong: phrases that would make the computer do something else."""
    pairs = list(zip(rows, decisions, strict=True))
    commands = [d for r, d in pairs if r["intent"] != OTHER]
    acted = [(r, d) for r, d in pairs if not d.to_llm]
    good = sum(d.intent == r["intent"] for r, d in acted)
    return {"right": good / len(commands), "wrong": (len(acted) - good) / len(rows), "wrong_n": len(acted) - good}


def rules(rows: list[dict]) -> list[Decision]:
    answers = json.loads((ROOT / "neo_rules.json").read_text("utf-8"))["answers"]
    return [Decision(answers[r["text"]], 1.0, answers[r["text"]] == OTHER, False) for r in rows]


def interval(rows: list[dict], a: list[Decision], b: list[Decision]) -> tuple[float, float]:
    """95% bootstrap interval of the difference in commands done, over the same phrases."""
    done = [[not d.to_llm and d.intent == r["intent"] for r, d in zip(rows, x, strict=True)] for x in (a, b)]
    keep = [r["intent"] != OTHER for r in rows]
    gap = np.array(done[0], float)[keep] - np.array(done[1], float)[keep]
    rng = np.random.default_rng(0)
    means = rng.choice(gap, (10_000, len(gap))).mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def main() -> int:
    embed = E5()
    train, test, english = (read(DATA / f"{n}.jsonl") for n in ("train", "test", "test_en"))
    texts, truth = [r["text"] for r in test], [r["intent"] for r in test]
    print(f"{len(train)} phrases to learn from, {len(test)} to measure, {len(english)} in English\n")
    print("| | Best guess is right | Commands done without the LLM | Wrong actions |")
    print("| --- | ---: | ---: | ---: |")
    by_rules = rules(test)

    def line(name: str, rows: list[dict], decisions: list[Decision], accuracy: float) -> dict:
        s = score(rows, decisions)
        print(f"| {name} | {accuracy:.1%} | {s['right']:.1%} | {s['wrong_n']} of {len(rows)} |")
        return s

    def accuracy(rows: list[dict], decisions: list[Decision]) -> float:
        return float(np.mean([d.intent == r["intent"] for r, d in zip(rows, decisions, strict=True)]))

    line("Rules of NEO", test, by_rules, accuracy(test, by_rules))
    routers = {}
    for name, kind in (("How it is written", "pieces"), ("Both", "both"), ("What it means", "meaning")):
        routers[kind] = Router.train(train, kind, embed)
        decisions = routers[kind].route_many(texts)
        result = line(name, test, decisions, accuracy(test, decisions))
    router = routers["meaning"]
    foreign = router.route_many([r["text"] for r in english])
    line("What it means, in English", english, foreign, accuracy(english, foreign))

    print("\n| | Right | Wrong actions | Phrases that need the LLM |\n| --- | ---: | ---: | ---: |")
    for path in sorted((ROOT / "results").glob("*.json")):
        llm = json.loads(path.read_text("utf-8"))
        alone = [Decision(llm["answers"][t], 1.0, llm["answers"][t] == OTHER, False) for t in texts]
        together = [o if d.to_llm else d for d, o in zip(decisions, alone, strict=True)]
        for name, found, asked in (
            (f"{llm['model']} alone", alone, len(test)),
            (f"Router, then {llm['model']}", together, sum(d.to_llm for d in decisions)),
        ):
            print(
                f"| {name} | {accuracy(test, found):.1%} | {score(test, found)['wrong_n']} | {asked} of {len(test)} |"
            )

    low, high = interval(test, decisions, by_rules)
    print(f"\nAgainst the rules: {low:+.0%} to {high:+.0%} commands done (95%).")
    p = router.probabilities(texts)
    right = np.array([router.labels[i] for i in p.argmax(1)]) == truth
    raw = router.scale
    router.scale = 1.0
    loose = router.probabilities(texts).max(1)
    router.scale = raw
    before, after = calibration_error(loose, right), calibration_error(p.max(1), right)
    print(f"Calibration error: {before:.3f} before, {after:.3f} after.")
    print(f"Acts from {router.threshold:.0%} sure, chosen with cross-validation ({router.cv_accuracy:.1%} right).")

    print("\n| Acts from | Commands done without the LLM | Wrong actions |\n| ---: | ---: | ---: |")
    chosen = router.threshold
    for t in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        router.threshold = t
        s = score(test, router.route_many(texts))
        print(f"| {t:.0%} | {s['right']:.1%} | {s['wrong_n']} |")
    router.threshold = chosen

    print("\nWrong actions:")
    for r, d in zip(test, decisions, strict=True):
        if not d.to_llm and d.intent != r["intent"]:
            print(f"- {r['text']}: {d.intent}, was {r['intent']} ({d.confidence:.2f})")
    router.route(texts[0])
    times = []
    for text in texts:
        start = time.perf_counter()
        router.route(text)
        times.append((time.perf_counter() - start) * 1000)
    print(f"\nTime per phrase: {np.median(times):.1f} ms, 95% under {np.percentile(times, 95):.1f} ms.")
    return 0 if result["right"] >= MIN_RIGHT and result["wrong"] <= MAX_WRONG else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
