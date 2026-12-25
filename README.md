# Football Playing Agent (RoboCup 2D Soccer)

A decision-making agent for the **RoboCup 2D Soccer Simulation**. Eleven of these
agents form a team; each one decides, every simulation cycle, what its single player
should do, with the ball or without it. This repository is our **agent algorithm** —
the part we wrote. The simulation environment, the match server and the base
interface were provided by the course and are **not** included here (see
[Running it](#running-it)).

Course: **AIL7025, Assignment 3 (Phase 2)**. Authors: **Vraj Nasit** and
**Pushkar Vikrant Deshmukh**.

## What it does

Each cycle the agent reads the world (ball, teammates, opponents, offside line) and
chooses an action. There are two cases:

**With the ball** — it runs a depth-limited **expectiminimax search with alpha-beta
pruning**. It generates candidate moves — shoot, pass, through-pass, self-pass
(kick-and-run), dribble, hold — orders them, and for each one the opponent's best
interception is modelled at the MIN node. States are scored by a weighted evaluation
function (ball progress toward goal, shooting chance, pressure, danger near our own
goal, and so on). A separate **shot model** — a logistic fit on 188 shots from our
Phase-1 replays — estimates the probability a given shot scores. The search is bounded
by the per-cycle time budget and prefers to finish the plan it began last cycle rather
than abandon a multi-touch move halfway.

**Without the ball** — field players are assigned roles (press the carrier, cover the
goal, mark, or support the attack) by a small assignment step. The presser predicts the
carrier's run and intercepts along it; the tackle direction is itself chosen by a short
search over outcomes; off-ball attackers move to the offside line and into space.

The design is summarised, with the Phase-1 → Phase-2 reasoning, in
[`report.txt`](report.txt).

## Results

Final tournament grading. Win-draws-losses against each opponent, with that
matchup's contribution to the grade in parentheses, ordered best to worst.

| Opponent | W-D-L | Grade |
|---|---|---|
| Starter | 10-0-0 | +4.2 |
| Expectimax | 10-0-0 | +2.5 |
| Counter-attack | 7-4-2 | +0.5 |
| Depth-2 (anti-HELIOS) | 6-6-2 | +0.3 |
| Lookahead | 0-11-4 | -0.3 |
| Depth-2 (learned eval) | 2-1-9 | -1.1 |
| HELIOS | 0-3-10 | -2.0 |

**Overall:** group 3, placed **6 of 16**, did not reach the knockout stage.

The agent swept the Starter and Expectimax opponents and won its series against
Counter-attack and anti-HELIOS, but was held to draws by Lookahead and lost to the
stronger searching opponents (learned-eval Depth-2 and HELIOS) — the same weaknesses
the Phase-2 changes in [`report.txt`](report.txt) were aimed at. (The report refers to
these opponents by their Phase-1 names.)

## Files

| File | What it is |
|---|---|
| `agent.py` | The whole agent. `Agent1` is the submission; `Agent2` is an unused stub. |
| `report.txt` | Short report: what Phase-1 results showed and every change made for Phase-2. |

`agent.py` is organised as: `WorldSnapshot` (reads the world once per cycle),
`Agent1.on_ball` / `max_value` / `min_value` (the search), the action generators
(`shoot`, `pass_`, `through_pass`, `self_pass`, `dribble`), the `evaluation_function`
and `shot_probability` model, and the off-ball half (`defend`, `press_ball_carrier`,
`best_tackle_direction`, `support_attack`, `assign_roles`). Tunable constants sit at
the top of `Agent1` with a comment each.

## Running it

This file is **not** runnable on its own. It depends on the course framework, which
provides:

- `src.student.interface` — the `StarterAgent` base class and the `Action`, `Tools`
  and `note` helpers the agent calls.
- [`pyrusgeom`](https://pypi.org/project/pyrusgeom/) — 2D geometry (`Vector2D`,
  `AngleDeg`).
- the RoboCup 2D soccer server (`rcssserver`) and a runner that starts a match.

To run it, drop `agent.py` into the course's starter kit as the student agent
(the framework imports `Agent1` from it), install `pyrusgeom`, start the soccer
server, and launch a match the way the assignment instructions describe. The agent
reads coordinates from our team's point of view (our goal at `x = -52.5`).

## Authors

Joint work by Vraj Nasit (2026JCS2765) and Pushkar Vikrant Deshmukh (2026JRB2573)
for AIL7025.

## License

MIT, see [`LICENSE`](LICENSE).
