"""Runs the rules of NEO over the test phrases: python evals/neo_rules.py path/to/neo

The answers are saved in neo_rules.json, so the comparison does not need NEO installed.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
NAMES = {"get_weather": "weather", "set_volume_percent": "volume_set", "take_screenshot": "screenshot"}
NAMES |= {"shutdown_pc": "power_off", "restart_pc": "restart", "sleep_pc": "sleep_lock", "lock_pc": "sleep_lock"}
WAYS = {"subir": "volume_up", "bajar": "volume_down", "silenciar": "mute", "siguiente": "media_next"}
WAYS |= {"anterior": "media_previous", "pausa": "media_pause", "play": "media_play"}
CALLS = {"remember": "remember", "schedule_from_voice": "reminder", "look": "look_screen"}
CALLS |= {"_now_time": "time", "_now_date": "date"}


def name(command) -> str:
    if command is None:
        return "other"
    if command.action in ("set_volume", "media_control"):
        return WAYS[next(iter(command.args.values()))]
    if command.action:
        return NAMES.get(command.action, command.action)
    called = [command.run.__name__, *command.run.__code__.co_names]
    return next((CALLS[c] for c in called if c in CALLS), "unknown")


def main() -> int:
    neo = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(neo))
    from neo.brain.intents import parse

    commit = subprocess.check_output(["git", "-C", str(neo), "rev-parse", "HEAD"], text=True).strip()
    lines = (ROOT.parent / "data" / "test.jsonl").read_text("utf-8").splitlines()
    answers = {text: name(parse(text)) for text in (json.loads(line)["text"] for line in lines)}
    out = json.dumps({"commit": commit, "answers": answers}, ensure_ascii=False, indent=1)
    (ROOT / "neo_rules.json").write_text(out + "\n", "utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
