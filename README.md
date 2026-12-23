# intent-router

[![ci](https://github.com/cxnieto/intent-router/actions/workflows/ci.yml/badge.svg)](https://github.com/cxnieto/intent-router/actions/workflows/ci.yml)

"Sube el volumen" does not need a language model. This small classifier decides in about 3 milliseconds whether a voice command in Spanish is a known action. If it is not sure, it leaves the phrase to the LLM.

It comes from [NEO](https://github.com/cxnieto/neo), my voice assistant, which decides with rules written by hand. I wanted to know how much a trained model would improve them. It is not part of NEO yet.

```text
$ intent-router route "abre spotify"
open_app                     open_app 0.99  4 ms  abre spotify

$ intent-router route "por qué se apagan las estrellas"
ask the LLM                  other 0.98  7 ms  por qué se apagan las estrellas
```

## Try it

```bash
pip install -e .
intent-router route "sube el volumen"
```

The first time it downloads the embedding model, about 120 MB. The trained router is in `router.npz` and weighs 20 KB. To train it with your own phrases: `intent-router train data.jsonl -o router.npz`.

## Results

It learns from 444 phrases and is measured on 180 different ones, more colloquial on purpose: "ta muy duro, bájale", "tranca la pantalla". There are 24 actions and one class for everything else. A wrong action is the worst mistake, because the computer does something that nobody asked for.

| | Commands done without the LLM | Wrong actions |
| --- | ---: | ---: |
| Rules of NEO | 24.3% | 16 of 180 |
| **intent-router** | **45.8%** | **2 of 180** |

Over the same phrases, the improvement is between 12 and 31 points (95% interval). One of the 16 mistakes of the rules turned the computer off when asked "apágale el sonido a esto".

### Against a language model

The same phrases, with the list of actions and what each one means in the prompt. The models ran in GitHub Actions, on CPU ([workflow](.github/workflows/llm.yml), [answers](evals/results)).

| | Right | Wrong actions | Phrases that need the LLM | Time of the LLM per phrase |
| --- | ---: | ---: | ---: | ---: |
| qwen2.5 1.5B alone | 53.3% | 77 | 180 | 0.7 s |
| Router, then qwen2.5 1.5B | 62.8% | 60 | 112 | |
| qwen2.5 7B alone | 83.9% | 28 | 180 | 1.9 s |
| Router, then qwen2.5 7B | 85.6% | 26 | 112 | |

The 7B model understands more phrases than the router, but it makes far more wrong actions, because it never says that it is not sure. Together they get about the same quality as the 7B alone with 38% fewer calls.

## How it works

1. **Embedding.** `multilingual-e5-small` turns the phrase into numbers that depend on its meaning. It runs on CPU with ONNX.
2. **Classifier.** A logistic regression written in NumPy, trained in seconds.
3. **Calibration.** One number, the temperature, makes the confidence honest. On the test phrases the error goes from 0.165 to 0.061.
4. **Threshold.** The lowest confidence that keeps wrong actions under 2% in cross-validation. It came out at 90%.
5. **Confirmation.** Turning off, restarting, locking and closing programs are marked so that the assistant asks first.

The threshold is a choice, and the table shows its price:

| Acts from | Commands done without the LLM | Wrong actions |
| ---: | ---: | ---: |
| 0% | 77.8% | 37 |
| 70% | 63.9% | 11 |
| 80% | 56.9% | 4 |
| **90%** | **45.8%** | **2** |
| 95% | 34.0% | 1 |

### A decision I did not change

I also tried adding pieces of words to the embedding. In cross-validation it was no better, so I chose the simple version before looking at the test. On the test the other one was better: 54.2% and no wrong actions. I kept my choice, because choosing with the test makes its numbers stop being a measurement. It is the first thing to check with new phrases.

It was trained only in Spanish. On 60 phrases in English it did 60.4% of the commands with 1 wrong action.

## Limits

- The phrases were written for this project. They are not recordings of people, and Whisper also makes mistakes that are not here. Real phrases of NEO are the next step.
- It says which action, not its details. For "abre spotify" it answers `open_app`, and something else has to take out "spotify".
- The rules of NEO were not made for phrases this colloquial. With simple commands the difference would be smaller.
- With 180 phrases, 2 wrong actions could easily be 1 or 6 in another sample.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
python evals/run_evals.py
```

MIT License
