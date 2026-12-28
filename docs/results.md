# Playing strength evidence

## Rook 1.0 · 180M positions

Metal 13 on RTX 5060 Ti, seed 0. One pass, 360,000 updates, 939,451 parameters. The trainer recorded 13.27 hours at 3,769 positions/s.

### DeepMind full lines

| Model | All 10,000 | Rated 2000+ (1,855) |
|---|---:|---:|
| Rook 1.0 | 7,952 (79.52%) | 718 (38.71%) |
| Hinge | 7,857 (78.57%) | 667 (35.96%) |
| Pawn | 7,465 (74.65%) | 570 (30.73%) |

Versus Hinge, Rook gained 534 solutions and dropped 439. The 82% target required 8,200. Historical baselines use the same benchmark. These puzzles have been used across model generations.

### Searchless matches

Each starting position was played twice with colors reversed. All results are from Rook 1.0’s perspective. Each draw earns half a point. The primary test uses 4,096 held-out starts. The extension uses 904 development starts. The interval is a paired bootstrap over starts with 10,000 resamples. The Pawn target requires the lower primary bound to exceed 50%.

| Opponent | Split | W / D / L | Score | 95% interval |
|---|---|---:|---:|---:|
| Pawn | primary | 2086 / 4563 / 1543 | 53.31% | 52.61%–54.02% |
| Pawn | extension | 467 / 1019 / 322 | 54.01% | 52.54%–55.48% |
| Pawn | all | 2553 / 5582 / 1865 | 53.44% | 52.80%–54.07% |
| Hinge | primary | 2270 / 4289 / 1633 | 53.89% | 53.16%–54.61% |
| Hinge | extension | 501 / 950 / 357 | 53.98% | 52.43%–55.53% |
| Hinge | all | 2771 / 5239 / 1990 | 53.91% | 53.25%–54.56% |

Replayed every move and checked every termination against the sealed schedule. Greedy legal moves with no search, automatic draws at threefold repetition, 100 halfmoves without progress or 240 plies. Results apply to this schedule, these checkpoints and this single training seed.

The primary score against Pawn cleared the preselected 50% lower-bound threshold. The 1,808 extension games per opponent are excluded from this decision. The older development matches below used different starting positions.

We validated 180,000,000 accepted positions across 3,600 shards, including a final full-file readback. The builder recorded 462,627,599 continuation lines. Engine quality checks sampled 10,800 comparisons across 18 windows. The final ranking supplement contains 3,951,561 comparisons.

## Rook 0.9 Hinge development match

The paired development set contained 3,391 starting positions, each played with colors reversed, for 6,782 games per matchup. Wins count as one point and draws as half a point.

| Matchup | Score | 95% interval |
|---|---:|---:|
| Hinge vs Pawn | 48.81% | 47.95–49.67% |
| Endurance vs Pawn | 48.15% | 47.30–49.00% |
| Hinge vs Endurance | 50.70% | 49.85–51.56% |

Hinge recorded 1,686 wins, 3,248 draws and 1,848 losses against Pawn. Its paired change against Pawn versus Endurance was +0.66 percentage points, with an interval from −0.49 to +1.79 points. This leaves the size and direction of the difference uncertain.

One artificial position with impossible promoted material was excluded from all matchups. Intervals used 10,000 bootstrap resamples of starting pairs. These results cover one training seed and a development set. A separate reserved match is needed to establish superiority.
