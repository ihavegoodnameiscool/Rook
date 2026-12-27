![Rook — Searchless chess research](docs/rook.svg)

# Rook

A **939,451-parameter** chess network that selects a legal move from the current board in a single forward pass. Its recurrent blocks share weights. No game tree, engine calls or search at inference.

[Train on your own games](docs/training.md) · [Results](docs/results.md) · [Architecture](src/sovereign.py) · [Rook Metal](https://github.com/ihavegoodnameiscool/Rook-Metal)

## Rook 1.0 progress

**27 December 2026 · Training in progress.** The first 30 million positions have passed through the flagship on an RTX 5060 Ti using Metal 13. All 180 million dataset positions have completed validation. Rook 1.0 has no final benchmark scores yet.

| Milestone | Status |
|---|---|
| Data validation | 3,600 shards × 50,000 positions |
| Training | One pass planned, 360,000 optimizer updates |
| DeepMind | Goal of 8,200 full solves on 10,000 puzzles |
| Playing strength | Reserved comparison against Hinge and Pawn, both colors |

The previous model, **Rook 0.9 Hinge**, solved 78.57% of the puzzle set and scored 48.81% against Pawn over 6,782 development games. See [how the results were measured](docs/results.md).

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
