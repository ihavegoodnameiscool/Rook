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

Training is underway as of 27 December 2026. We validated 180,000,000 accepted positions across 3,600 shards, including a final full-file readback. The builder recorded 462,627,599 continuation lines. Engine quality checks sampled 10,800 comparisons across 18 windows. The final ranking supplement contains 3,951,561 comparisons.

The flagship passed 30M positions at approximately 3,785 positions per second on one 8 GB RTX 5060 Ti. This snapshot includes training overhead. It is not a final speed benchmark.

Hinge solved 7,857 of 10,000 DeepMind puzzles. The flagship target is 8,200 full solutions. The new primary match uses 4,096 reserved starts with colors reversed for 8,192 games per opponent. The 1,808 extra games are reported separately. A win scores one point, a draw half. The Pawn goal requires a paired 95% lower bound above 50%. The earlier development games use different starts.
