"""intent-router train data.jsonl -o router.npz | intent-router route "sube el volumen" """

from __future__ import annotations

import argparse
import sys
import time

from .embed import E5
from .router import Router, read


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="intent-router", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="learn from a JSONL file with text and intent")
    train.add_argument("data")
    train.add_argument("-o", "--out", default="router.npz")
    route = commands.add_parser("route", help="say what to do with a phrase, or with each line of the input")
    route.add_argument("text", nargs="*")
    route.add_argument("-m", "--model", default="router.npz")
    ns = parser.parse_args(argv)
    embed = E5()
    if ns.command == "train":
        router = Router.train(read(ns.data), embed=embed)
        router.save(ns.out)
        print(f"{len(router.labels)} intents, {router.cv_accuracy:.1%} right in cross-validation")
        print(f"acts when it is at least {router.threshold:.0%} sure, saved to {ns.out}")
        return 0
    router = Router.load(ns.model, embed)
    for text in [" ".join(ns.text)] if ns.text else map(str.strip, sys.stdin):
        if not text:
            continue
        start = time.perf_counter()
        d = router.route(text)
        took = (time.perf_counter() - start) * 1000
        action = "ask the LLM" if d.to_llm else f"{d.intent}{' (confirm first)' if d.confirm else ''}"
        print(f"{action:28} {d.intent} {d.confidence:.2f}  {took:.0f} ms  {text}")
    return 0
