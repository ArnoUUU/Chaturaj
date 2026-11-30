# Greedy bots (bot/greedy.py)

Lightweight baseline: a hand-written eval under paranoid alpha-beta. No network. Built 2026-11-25
on branch `greedy-bots`. The GUI lists the three presets as "Greedy: <name>".

## Eval (the bot is `me`)

Terms are added along the search line, so a node's value is "value to go" and the transposition
table stays valid whatever path reached it. Rounds = turn // 4. Depth is counted in plies (4 = 1 round).

| Term | Default |
|---|---|
| Points I score (captures, check bonuses, end bonuses) | +1 x points |
| Capturing an enemy king, rounds 0-9 | +4, on top of its 3 points |
| Each of my pieces lost | -1.2 x its value (loss aversion) |
| Losing a pawn, rounds 0-14 | -2 extra |
| Endgame (a pawn within 2 squares of promotion, or a king captured after round 10; sticky) | -1 extra per piece lost |
| Losing my king | -(30 - round) x active kings, until round 30; `king_floor` (default 0) is added after |
| Trade (I capture, then lose a piece worth no more within one round) | `trade_bonus` (0 / 1 / 3) |
| Threat penalty at leaves | my attacked pieces x 0.9 / 0.6 / 0.4 by how soon the attacker moves before my turn, net of my defenders; if I am to move I can save the biggest |
| Game over | placement by points: +150 / -20 / -40 / -100, ties share |
| Two players left | the mover may claim the win, tried at every such node |

Search: iterative deepening, captures first, capture-only quiescence (`qdepth`), transposition table.

## Presets

- `greedy`: full eval with the threat penalty, depth 4.
- `greedy-trade`: the same plus +1 per trade.
- `naive`: depth 2, no threat penalty, loss weight 1, no king/pawn rules, +3 trade bonus before round 15, +0.6 per pawn move after round 15.

## Time per move (pure Python, this laptop)

Seconds per move at a fixed depth in plies; `python -m bot.greedy time --depths 1 2 3 4 5 6`.
About 8-20k nodes/s.

| Depth | greedy opening | greedy middle | naive opening | naive middle |
|---|---|---|---|---|
| 4 | 0.08 | 0.49 | 0.04 | 0.07 |
| 5 | 1.4 | 2.5 | 0.27 | 0.49 |
| 6 | 15.8 | 7.7 | 1.5 | 2.8 |

Depths 1-3 take under 0.03 s. The endgame sample has two players left, so claiming the win prunes the tree to ~0.01 s at every depth; it is not representative.

## Matches (`scripts/greedy_match.py`, `scripts/greedy_run_all.sh`)

One test player against three copies of the opponent, 24 openings (4 random plies) x 4 seats = 96 games,
250 ms per move for greedy and max^n, 300 MCTS simulations for the MLP. Score = pairwise points of 3
(1.5 = even), +-2 SE. Games not finished by ply 300 are scored on current points ("unfinished").
Per-game records: `logs/greedy/results/<test>_vs_<opp>.jsonl`.

| Test | vs 3x max^n + nnue-v1 | vs 3x MCTS + supervised MLP (BEST_taran0915) |
|---|---|---|
| greedy | 1.92 +- 0.23 (beat all 3: 40%, 5 unfinished) | 2.35 +- 0.20 (60%, 2 unfinished) |
| greedy-trade | 1.98 +- 0.22 (42%, 9 unfinished) | 2.30 +- 0.21 (58%, 0 unfinished) |
| naive | 0.54 +- 0.21 (10%, 13 unfinished) | 1.39 +- 0.27 (32%, 0 unfinished) |

Reading: the full greedy eval beats the supervised MLP clearly and the current max^n engine moderately.
The +1 trade bonus makes no measurable difference. `naive` loses to both. For scale, the playground's
paranoid + table v2 scored 2.57 of 3 against the same max^n engine (500 ms, `best_models/README.md`), so
greedy sits below it, but those runs use a different harness and budget.

## Caveats

- The playground's paranoid + table bots only run in the Rust arena, so they were not played directly; nnue-v1 is the common reference.
- Opponents and greedy share the 250 ms budget, but greedy is Python and the opponents use the compiled core or torch, so node counts differ.
- No ablation of the threat penalty yet (`Params(threat=False)`); the loss weight, pawn penalty and king bonus are untuned.
- The king-loss penalty stops at round 30 as specified, so late king trades are cheap (3.6); `king_floor` is the knob.
