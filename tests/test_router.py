import json
from pathlib import Path

import numpy as np
import pytest

from intent_router import classifier
from intent_router.features import Features, normalize, pieces
from intent_router.router import ALWAYS_CONFIRM, OTHER, Router, read

DATA = Path(__file__).parent.parent / "data"
ROWS = [
    {"text": f"{verb} {what}", "intent": intent}
    for intent, verb in (("volume_up", "sube"), ("volume_down", "baja"), ("power_off", "apaga"), (OTHER, "explica"))
    for what in ("el volumen", "la musica", "la pc", "el sonido", "todo", "eso ya")
]


def fake_embed(texts: list[str]) -> np.ndarray:
    return np.stack([pieces(t)[:512] + 0.01 for t in texts])


@pytest.fixture(scope="module")
def router() -> Router:
    return Router.train(ROWS, "pieces")


def test_normalize():
    assert normalize("  ¿Qué HORA es?, ¡ya!") == "que hora es ya"


def test_pieces_have_size_one_and_survive_empty_text():
    assert np.linalg.norm(pieces("sube el volumen")) == pytest.approx(1)
    assert not pieces("¿?").any()


def test_nothing_to_route(router):
    assert router.route_many([]) == []


def test_training_reaches_the_minimum():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(60, 5)).astype(np.float32), np.arange(60) % 3
    w = classifier.train(x, y, 3, l2=0.01, steps=3000).astype(np.float64)
    x1 = np.hstack([x, np.ones((60, 1))])
    slope = x1.T @ (classifier.softmax(x1 @ w) - np.eye(3)[y]) / 60 + 0.01 * w
    assert np.abs(slope).max() < 1e-4


def test_folds_spread_each_class():
    y = np.repeat([0, 1, 2], [10, 15, 5])
    part = classifier.folds(y)
    assert all(np.bincount(part[y == c]).tolist() == [n] * 5 for c, n in ((0, 2), (1, 3), (2, 1)))


def test_temperature_fixes_too_much_confidence():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(4000, 4))
    y = np.array([rng.choice(4, p=p) for p in classifier.softmax(z)])
    assert classifier.temperature(z * 3, y) == pytest.approx(3, rel=0.15)


def test_calibration_error():
    assert classifier.calibration_error(np.full(100, 0.7), np.arange(100) < 70) == pytest.approx(0, abs=1e-9)
    assert classifier.calibration_error(np.full(10, 0.95), np.zeros(10)) == pytest.approx(0.95)


def test_known_command(router):
    router.threshold = 0.5
    d = router.route("sube el volumen")
    assert (d.intent, d.to_llm, d.confirm) == ("volume_up", False, False)


def test_dangerous_commands_ask_first(router):
    router.threshold = 0.5
    assert router.route("apaga la pc").confirm
    assert "power_off" in ALWAYS_CONFIRM


def test_low_confidence_and_other_go_to_the_llm(router):
    router.threshold = 0.5
    assert router.route("explica eso ya").to_llm
    router.threshold = 1.01
    d = router.route("sube el volumen")
    assert d.to_llm and d.intent == "volume_up"


def test_threshold_keeps_wrong_actions_low(router):
    p = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.1, 0.9]])
    small = Router(router.features, router.weights, [OTHER, "x"], 1.0, 0.0)
    assert small._threshold(p, np.array([0, 0, 0, 0])) == 0.91
    assert small._threshold(p, np.array([0, 0, 0, 1])) == 0.2


def test_save_and_load_give_the_same_answers(tmp_path):
    router = Router.train(ROWS, "both", fake_embed)
    router.save(tmp_path / "r.npz")
    again = Router.load(tmp_path / "r.npz", fake_embed)
    texts = [r["text"] for r in ROWS]
    assert np.allclose(router.probabilities(texts), again.probabilities(texts), atol=0.01)
    assert (again.threshold, again.labels) == (router.threshold, router.labels)


def test_features_center_the_embeddings():
    f = Features("meaning", fake_embed)
    f.fit([r["text"] for r in ROWS])
    assert np.linalg.norm(f(["sube el volumen"])) == pytest.approx(1)


def test_no_test_phrase_is_in_the_training_data():
    train = {normalize(r["text"]) for r in read(DATA / "train.jsonl")}
    test = [normalize(r["text"]) for r in read(DATA / "test.jsonl")]
    assert not train & set(test)
    assert len(test) == len(set(test))


def test_every_intent_is_in_all_the_data():
    names = [{r["intent"] for r in read(DATA / f"{n}.jsonl")} for n in ("train", "test", "test_en")]
    assert names[0] == names[1] == names[2]


def test_neo_answers_cover_the_test_and_use_known_names():
    rows = read(DATA / "test.jsonl")
    answers = json.loads((DATA.parent / "evals" / "neo_rules.json").read_text("utf-8"))["answers"]
    assert set(answers) == {r["text"] for r in rows}
    assert set(answers.values()) <= {r["intent"] for r in rows}
