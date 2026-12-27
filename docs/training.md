# Train a Rook policy

The starter uses the real rank architecture with a simple legal-move policy loss. It starts from random weights. The full research run also uses teacher distributions, action comparisons, auxiliary losses and a separate training stack. Expect different results.

## Setup

Use Python 3.12. Create an environment with `python -m venv .venv`, then activate it with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

Install the packages and build the native feature libraries.

```bash
python -m pip install -r requirements.txt
python build_native.py
python rook.py check
```

On macOS, use the Xcode command-line tools. On Linux, install g++ or clang++. On Windows, use LLVM clang++ from a developer shell with the Windows SDK and C++ build tools available. Set the CXX environment variable to the compiler executable if auto-detection fails. Rebuild after changing platforms. The native build was tested on macOS.

## Prepare your data

Use a UTF-8 CSV with headers `fen,move`. Store the position **before** the move. The move belongs to the side to play. For example, the first two rows of a game can look like this.

```csv
fen,move
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1,e2e4
rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1,e7e5
```

Use standard chess, coordinate moves such as `e1g1` for castling, and a lowercase `q` for queen promotion. Underpromotions have no distinct policy slot. Illegal moves, null moves, terminal boards and underpromotions are rejected with the CSV line number. Check that your data license permits the intended use.

## Train and predict

```bash
python rook.py train my.csv --epochs 3 --batch-size 16 --output policy.safetensors
python rook.py predict policy.safetensors --fen "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
```

For NVIDIA GPUs, install CUDA-enabled PyTorch and put `--device cuda` before the subcommand. Lower the batch size if memory runs out. The CSV is loaded into RAM, so start small. Each epoch prints mean cross-entropy over the legal moves. Keep evaluation games separate and measure strength independently. Output files contain model weights only. Use a fresh output path for each run.

## Optional Rook Metal integration

Clone [Rook-Metal](https://github.com/ihavegoodnameiscool/Rook-Metal) alongside this checkout, then run these commands from Rook.

```bash
python -m pip install ../Rook-Metal
python rook.py train examples/opening.csv --metal --output metal-demo.safetensors
```

This uses the standalone Trainer with the same policy objective and AdamW settings. It does not enable the experimental chess-specific Metal 13 kernels or depend on the private flagship dataset.
