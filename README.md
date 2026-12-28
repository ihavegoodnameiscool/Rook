![Rook — Searchless chess research](docs/rook.svg)

# Rook

A **939,451-parameter** chess network that selects a legal move from the current board in a single forward pass. Its recurrent blocks share weights. No game tree, engine calls or search at inference.

[Train on your own games](docs/training.md) · [Results](docs/results.md) · [Architecture](src/sovereign.py) · [Rook Metal](https://github.com/ihavegoodnameiscool/Rook-Metal)

## Rook 1.0 results

**28 December 2026 · Training complete.** Rook 1.0 scored **53.31% against Pawn** and **53.89% against Hinge** over 8,192 held-out searchless games per opponent. Each draw counts for half a point. Rook solved **7,952 of 10,000 DeepMind puzzles**, 248 short of the 82% goal.

One pass over 180M positions took 13h 16m on an 8 GB RTX 5060 Ti with Metal 13. The trainer averaged 3,769 positions/s across 360,000 updates, including optimizer steps and periodic saves. [Match records, confidence intervals and puzzle breakdown](docs/results.md).

## Train a tiny example

Use Python 3.12 and a C++17 compiler. From a terminal in a fresh Python environment, run the following commands. CPU works. No external dataset, GPU, Rook Desk or existing weights are required.

```bash
git clone https://github.com/ihavegoodnameiscool/Rook.git
cd Rook
python -m pip install -r requirements.txt
python build_native.py
python rook.py check
python rook.py train examples/opening.csv --output demo.safetensors
python rook.py predict demo.safetensors
```

The check should print **939,451 parameters**. Prediction prints one legal UCI move such as `g1f3`. The ten example positions test the workflow. They are much too few to learn strong chess.

## What you can run

- [rook.py](rook.py) trains a policy from your CSV and loads compatible weights for greedy prediction.
- [examples/opening.csv](examples/opening.csv) shows the FEN and UCI format, including Black to move and castling.
- [Training guide](docs/training.md) covers CUDA, optional Metal integration, custom inputs and troubleshooting.
- [Research source](src/) and [native encoders](native/) expose the chess model and earlier research infrastructure. The private 180M archive, production plans and trained checkpoints are excluded.

Run `python -m unittest discover -s tests -v` after building to check the CSV parser, move encoding and checkpoint round trip.
