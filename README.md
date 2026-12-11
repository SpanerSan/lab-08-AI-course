# ShopLearn — resumable inventory learning

A Python command-line implementation of the Lab 07 inventory learner. It uses the supplied shop model and compares order-up-to search, value iteration and Q-learning.

## Quick start

Use Python 3.12. From a fresh clone:

```sh
git clone https://github.com/SpanerSan/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m shoplearn train --fee 200 --days 1000 --seed 7 --out first.json
python -m shoplearn train --fee 200 --days 2000 --seed 7 --resume first.json --out final.json
python -m shoplearn evaluate final.json
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

On Windows, activate with `.venv\Scripts\activate` instead.

## Commands

- `train --fee F --days N --seed S --out FILE [--resume FILE] [--alpha A] [--half-life H] [--epsilon E]`: fee and seed are nonnegative integers, days positive. Alpha is in (0,1], half-life positive (inf allowed), epsilon in [0,1]. Defaults are 0.5, 50, 0.2; when resuming, omitted options inherit saved settings and explicit options must match. Days are additional days, not a total. Output may replace the resume file.
- `evaluate FILE`: JSON containing total days, fee, seed, score, optimum, regret, greedy policy and SHA-256 of the little-endian float64 Q table.
- `compare --fee F --days N --n-seeds K`: JSON comparison of the three routes, with at least two seeds. Runtime fields are indicative and may vary.

Invalid arguments and invalid checkpoints produce nonzero exit status and an error on stderr. A failed resume does not replace its output. Checkpoints are versioned JSON with a checksum; do not edit them by hand.

The discount is 0.95. The simulator and learning helpers are separated from the CLI. Both random streams and visit counts are restored, so splitting training across sessions does not change the Q table or replay earlier days.

## Reproducibility

Compare the evaluated hash of final.json above against a single run:

```sh
python -m shoplearn train --fee 200 --days 3000 --seed 7 --out single.json
python -m shoplearn evaluate single.json
```

The hashes and greedy policies should match exactly. Tests cover this property and the supplied learning checks. GitHub Actions runs tests on pushes. See DESIGN.md for implementation decisions and AI-use disclosure.
