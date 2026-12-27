import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import chess
import torch
import rook


class TestRook(unittest.TestCase):
    def test_black_and_castling(self):
        rows = list(rook.read_examples(rook.ROOT/"examples/opening.csv"))
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[0][-1], rows[1][-1])
        batch = rook.collate(rows)
        self.assertTrue(batch[2].gather(1, batch[3][:, None]).all())
        self.assertEqual(rows[8][-1], 4*64+6)

    def test_reject_bad_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"data.csv"
            for fen, uci in [(chess.STARTING_FEN, "e2e5"), (chess.STARTING_FEN, "0000"),
                             ("7k/P7/8/8/8/8/8/7K w - - 0 1", "a7a8n")]:
                p.write_text(f"fen,move\n{fen},{uci}\n")
                with self.assertRaisesRegex(ValueError, "line 2"):
                    list(rook.read_examples(p))

    def test_train_load_and_predict(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(csv=rook.ROOT/"examples/opening.csv", seed=7,
                                   output=Path(tmp)/"game.safetensors", batch_size=6,
                                   epochs=1, metal=False)
            rook.train(args, "cpu")
            with self.assertRaisesRegex(ValueError, "exists"):
                rook.train(args, "cpu")
            board = chess.Board()
            board.push_uci("e2e4")
            result = io.StringIO()
            with redirect_stdout(result):
                rook.predict(SimpleNamespace(weights=args.output, fen=board.fen()), "cpu")
            self.assertIn(chess.Move.from_uci(result.getvalue().strip()), board.legal_moves)
