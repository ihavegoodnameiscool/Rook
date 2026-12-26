# Playing strength evidence

## Rook 0.9 Hinge development match

The paired development set contained 3,391 starting positions, each played with colors reversed, for 6,782 games per matchup. Wins count as one point and draws as half a point.

| Matchup | Score | 95% interval |
|---|---:|---:|
| Hinge vs Pawn | 48.81% | 47.95–49.67% |
| Endurance vs Pawn | 48.15% | 47.30–49.00% |
| Hinge vs Endurance | 50.70% | 49.85–51.56% |

Hinge recorded 1,686 wins, 3,248 draws and 1,848 losses against Pawn. Its paired change against Pawn versus Endurance was +0.66 percentage points, with an interval from −0.49 to +1.79 points. This leaves the size and direction of the difference uncertain.

One artificial position with impossible promoted material was excluded from all matchups. Intervals used 10,000 bootstrap resamples of starting pairs. These results cover one training seed and a development set. A separate reserved match is needed to establish superiority.

## Rook 1.0

The Rook 1.0 source in this repository is an untrained draft. It has no playing strength score or checkpoint. The Hinge results above must not be attributed to Rook 1.0.
