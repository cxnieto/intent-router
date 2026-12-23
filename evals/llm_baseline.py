"""Asks a language model for the intent of each test phrase, to compare it with the router.

python evals/llm_baseline.py qwen2.5:3b [--url http://localhost:11434] [--out evals/results]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
MEANING = {
    "open_app": "open a program",
    "close_app": "close a program or window",
    "open_url": "open a website",
    "web_search": "search something on the internet",
    "search_files": "find a file or folder on the computer",
    "weather": "weather now or forecast",
    "volume_up": "make it louder",
    "volume_down": "make it quieter, without a number",
    "volume_set": "set the volume to a number or a fraction",
    "mute": "no sound at all",
    "media_next": "next song or video",
    "media_previous": "previous song or video",
    "media_pause": "pause what is playing",
    "media_play": "play or resume",
    "screenshot": "save an image of the screen",
    "look_screen": "read or describe what is on the screen",
    "time": "current time",
    "date": "current date",
    "remember": "store a fact about the user",
    "reminder": "alarm or reminder at a time",
    "type_text": "type text with the keyboard",
    "power_off": "turn the computer off",
    "restart": "restart the computer",
    "sleep_lock": "suspend or lock the computer",
    "other": "anything else: questions, conversation, writing, advice",
}
SYSTEM = (
    "You choose what a voice assistant for a computer has to do with what the user says in Spanish. "
    'Answer with JSON: {"intent": name}. The names are:\n' + "\n".join(f"- {k}: {v}" for k, v in MEANING.items())
)
SCHEMA = {"type": "object", "properties": {"intent": {"enum": list(MEANING)}}, "required": ["intent"]}


def ask(url: str, model: str, text: str) -> str:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    body = {"model": model, "messages": messages, "stream": False, "format": SCHEMA, "options": {"temperature": 0}}
    request = urllib.request.Request(f"{url}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as r:
        return json.loads(json.load(r)["message"]["content"])["intent"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--url", default="http://localhost:11434")
    parser.add_argument("--out", default=str(ROOT / "results"))
    ns = parser.parse_args()
    rows = [json.loads(line) for line in (ROOT.parent / "data" / "test.jsonl").read_text("utf-8").splitlines()]
    ask(ns.url, ns.model, "hola")
    answers, times = {}, []
    for row in rows:
        start = time.perf_counter()
        answers[row["text"]] = ask(ns.url, ns.model, row["text"])
        times.append((time.perf_counter() - start) * 1000)
    right = [answers[r["text"]] == r["intent"] for r in rows]
    commands = [ok for r, ok in zip(rows, right, strict=True) if r["intent"] != "other"]
    wrong = sum(not ok and answers[r["text"]] != "other" for r, ok in zip(rows, right, strict=True))
    report = {
        "model": ns.model,
        "right": sum(right) / len(rows),
        "commands_done": sum(commands) / len(commands),
        "wrong_actions": wrong,
        "median_ms": round(statistics.median(times)),
    }
    print("RESULT", json.dumps(report))
    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps({**report, "answers": answers}, ensure_ascii=False, indent=1)
    (out / f"{ns.model.replace(':', '-')}.json").write_text(text + "\n", "utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
