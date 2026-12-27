"""Train a searchless Rook policy on FEN/UCI pairs or score one position."""
import argparse
import csv
from pathlib import Path
import sys
import tempfile

import chess
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from board import encode_fen, uci_to_idx
from scoring import legal_moves


def position(fen):
    board = chess.Board(fen)
    if not board.is_valid() or board.is_game_over():
        raise ValueError("Expected a valid, playable standard chess position")
    pieces, rights, ep, flip = encode_fen(board.fen())
    legal = dict(legal_moves(board, flip))
    return (board, torch.as_tensor(pieces, dtype=torch.long),
            torch.tensor([rights, ep]), flip, legal)


def read_examples(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"fen", "move"}.issubset(reader.fieldnames or []):
            raise ValueError("Expected CSV columns fen,move")
        for row in reader:
            try:
                board, pieces, aux, flip, legal = position(row["fen"].strip())
                move = board.parse_uci(row["move"].strip())
                if not move or move.promotion not in (None, chess.QUEEN):
                    raise ValueError("Null moves and underpromotions are unsupported")
                index = uci_to_idx(move.uci(), flip)
                if legal.get(index) != move:
                    raise ValueError("Move encoding mismatch")
                yield pieces, aux, torch.tensor(list(legal)), index
            except (AttributeError, ValueError) as exc:
                raise ValueError(f"{path} line {reader.line_num} — {exc}") from exc


def collate(rows):
    pieces, aux, ids, targets = zip(*rows)
    legal = torch.zeros((len(rows), 4096), dtype=torch.bool)
    for i, indices in enumerate(ids):
        legal[i, indices] = True
    return torch.stack(pieces), torch.stack(aux), legal, torch.tensor(targets)


def objective(model, batch):
    pieces, aux, legal, targets = batch
    logits, _ = model(pieces, aux)
    return F.cross_entropy(logits.float().masked_fill(~legal, -torch.inf), targets)


def network(device, weights=None):
    try:
        from sovereign import build
    except OSError as exc:
        raise RuntimeError("Run python build_native.py with a C++17 compiler first") from exc
    model = build("rank")
    model.pilot = "atlas"
    if weights:
        model.load_state_dict(load_file(str(weights)), strict=True)
    return model.to(device)


def train(args, device):
    if args.output.exists():
        raise ValueError(f"{args.output} exists. Choose a fresh --output path")
    if args.output.suffix != ".safetensors":
        raise ValueError("Use a .safetensors output file")
    if not 1 <= args.batch_size <= 4096 or args.epochs < 1:
        raise ValueError("Use a batch size of 1–4096 and at least one epoch")
    examples = list(read_examples(args.csv))
    if not examples:
        raise ValueError("No examples found")
    torch.manual_seed(args.seed)
    model = network(device)
    loader = torch.utils.data.DataLoader(examples, batch_size=args.batch_size,
                                         shuffle=True, collate_fn=collate)
    def optimizer(params):
        return torch.optim.AdamW(params, lr=0.0003)

    if args.metal:
        from rook_metal import Trainer
        trainer = Trainer(model, objective, device=device, optimizer=optimizer, clip_norm=1.)
        step = trainer.train_step
    else:
        opt = optimizer(model.parameters())

        def step(batch):
            opt.zero_grad(set_to_none=True)
            loss = objective(model, [x.to(device) for x in batch])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite policy loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            return loss.item()

    for epoch in range(args.epochs):
        total = sum(step(batch) * len(batch[0]) for batch in loader)
        print(f"epoch {epoch+1} | {len(examples)} positions | mean policy loss {total/len(examples):.4f}")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as d:
        checkpoint = Path(d) / "model.safetensors"
        save_file(model.state_dict(), str(checkpoint))
        checkpoint.replace(args.output)
    print(f"Saved {args.output}")


@torch.inference_mode()
def predict(args, device):
    _, pieces, aux, _, legal = position(args.fen)
    model = network(device, args.weights).eval()
    logits, _ = model(pieces[None].to(device), aux[None].to(device))
    scores = logits[0, list(legal)].float()
    if not torch.isfinite(scores).all():
        raise ValueError("Invalid policy scores")
    print(list(legal.values())[scores.argmax().item()].uci())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("check", help="Load encoders and count model parameters")
    fit = sub.add_parser("train", help="Train on a small CSV in memory")
    fit.add_argument("csv", type=Path)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=1)
    fit.add_argument("--batch-size", type=int, default=16)
    fit.add_argument("--seed", type=int, default=7)
    fit.add_argument("--metal", action="store_true", help="Use the standalone rook-metal Trainer")
    play = sub.add_parser("predict", help="Print one greedy legal UCI move")
    play.add_argument("weights", type=Path)
    play.add_argument("--fen", default=chess.STARTING_FEN)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu")
    try:
        if args.action == "check":
            model = network(args.device)
            print(f"{args.device} | {sum(p.numel() for p in model.parameters()):,} parameters")
        elif args.action == "train":
            train(args, args.device)
        else:
            predict(args, args.device)
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
