![Rook — Searchless chess research](docs/rook.svg)

Rook is a research project exploring how much chess a small neural network can learn. It scores legal moves from the current board in one forward pass, without expanding a search tree.

[Model](src/sovereign.py) · [Training objective](src/candidate.py) · [Match results](docs/results.md) · [Rook Metal CUDA backend](https://github.com/ihavegoodnameiscool/Rook-Metal)

## Current status

Rook 0.9 Hinge scored **48.81%** against Pawn across 6,782 development games, with wins counting as one point and draws as half. See the [scorecard and limitations](docs/results.md).

Rook 1.0 is the untrained research draft in src. Its goal is to improve actual game results while remaining searchless and small. It has no benchmark score yet.

## Project layout

- src contains the Python model, objective, training loop and inference code.
- native contains portable C++ sources for the four board encoders.
- docs contains the banner and match summary.

The CUDA training optimizations have their own repository at [Rook Metal](https://github.com/ihavegoodnameiscool/Rook-Metal).

## Set up the native libraries

Install Python 3.12, a C++17 compiler, PyTorch, NumPy, python-chess and zstandard. From the repository root, run python3 build_native.py.

The script builds the four native libraries beside their Python wrappers in src. Then check that the model loads and report its parameter count.

    cd src
    python -c "from sovereign import build; m=build('rank'); print(f'{sum(p.numel() for p in m.parameters()):,} parameters')"

## Data and training

Training data, Stockfish assets, checkpoints, recovery state and machine-specific plans are not included. The source alone cannot reproduce a training run or launch one. The Hinge match data is summarized in docs/results.md; the Rook 1.0 draft has not been trained or benchmarked.
