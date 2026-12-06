"""Final test, run once: the chosen Q-learning configuration against the baselines on the test seeds (1000-1249).

Agents:
    q_s0 .. q_s4  the best table of each training seed of the winner (results/finalists/winner.txt):
                  the spread between training runs of the method
    heuristic     scripted baseline (agents/heuristic_agent.py)
    random        trivial baseline (the dummy agent's rule)
The delivered agent is one of the q_s* tables (the one named in winner.txt, chosen on the
validation seeds); its row is reported apart in the summary.

Every agent plays every test seed twice: a 10-minute and a 60-minute game.
Games go to results/final_test/games.csv as they finish; a rerun only plays the missing ones.

Usage:
    python -m sim.final_test
"""

import argparse
import csv
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np

from agents.heuristic_agent import HeuristicPolicy
from agents.q_agent import QAgent
from sim.evaluate import RandomPolicy
from sim.finalists import OUT_DIR as FINALISTS_DIR
from sim.finalists import read_csv
from sim.sweep import OUT_DIR as SWEEP_DIR
from sim.sweep import append_row
from sim.train_q import play

OUT_DIR = "results/final_test"
TEST_SEEDS = range(1000, 1250)
MINUTES = (10.0, 60.0)
TRAIN_SEEDS = range(5)


def winner() -> tuple[str, str]:
    """(configuration, name of the delivered agent, e.g. q_s2), from winner.txt."""
    config, table = open(os.path.join(FINALISTS_DIR, "winner.txt")).read().split()
    seed = re.search(r"_s(\d+)_best\.npz$", table).group(1)
    return config, f"q_s{seed}"


def make_policy(agent: str, config: str, game_seed: int):
    if agent == "heuristic":
        return HeuristicPolicy()
    if agent == "random":
        return RandomPolicy(game_seed)
    seed = int(agent.removeprefix("q_s"))
    return QAgent.load(os.path.join(SWEEP_DIR, "tables", f"{config}_s{seed}_best.npz"))


def run_game(agent: str, config: str, game_seed: int, minutes: float) -> dict[str, Any]:
    g = play(make_policy(agent, config, game_seed), game_seed, minutes)
    return {"agent": agent, "minutes": minutes, "game_seed": game_seed, "score": g["score"],
            "waves_cleared": g["waves_cleared"], "lives_lost": g["lives_lost"], "survived": g["truncated"],
            "frames": g["frames"], "shots": g["shots"]}


def summarize(games: list[dict[str, str]], delivered: str) -> list[dict[str, Any]]:
    rows = []
    q_agents = [f"q_s{s}" for s in TRAIN_SEEDS]
    for minutes in MINUTES:
        sel = [g for g in games if float(g["minutes"]) == minutes]
        for agent in [delivered, "heuristic", "random"]:
            gs = [g for g in sel if g["agent"] == agent]
            score = np.array([float(g["score"]) for g in gs])
            rows.append({"minutes": minutes, "agent": "q_agent (" + agent + ")" if agent == delivered else agent,
                         "games": len(gs), "score_mean": score.mean(), "score_std": score.std(ddof=1),
                         "score_median": float(np.median(score)),
                         "waves_mean": np.mean([float(g["waves_cleared"]) for g in gs]),
                         "lives_lost_mean": np.mean([float(g["lives_lost"]) for g in gs]),
                         "survived": sum(g["survived"] == "True" for g in gs)})
        # The method: one mean per training run, then mean and spread of the 5 runs
        means = np.array([np.mean([float(g["score"]) for g in sel if g["agent"] == a]) for a in q_agents])
        qs = [g for g in sel if g["agent"] in q_agents]
        rows.append({"minutes": minutes, "agent": "q-learning (5 training runs)", "games": len(qs),
                     "score_mean": means.mean(), "score_std": means.std(ddof=1),
                     "score_median": float(np.median([float(g["score"]) for g in qs])),
                     "waves_mean": np.mean([float(g["waves_cleared"]) for g in qs]),
                     "lives_lost_mean": np.mean([float(g["lives_lost"]) for g in qs]),
                     "survived": sum(g["survived"] == "True" for g in qs)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Final test on the test seeds (run once)")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    config, delivered = winner()
    agents = [f"q_s{s}" for s in TRAIN_SEEDS] + ["heuristic", "random"]
    games_csv = os.path.join(OUT_DIR, "games.csv")
    done = {(g["agent"], float(g["minutes"]), int(g["game_seed"])) for g in read_csv(games_csv)}
    # Longest games first, so the pool does not end waiting for one long game
    tasks = [(a, config, s, m) for m in sorted(MINUTES, reverse=True) for a in agents for s in TEST_SEEDS
             if (a, m, s) not in done]
    print(f"Configuration {config}, delivered agent {delivered}\n{len(tasks)} games to play", flush=True)

    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_game, *t) for t in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            append_row(games_csv, future.result())
            if i % 100 == 0 or i == len(tasks):
                elapsed = time.perf_counter() - start
                print(f"  [{i}/{len(tasks)}] ({elapsed / 60:.0f} min, ~{elapsed / i * (len(tasks) - i) / 60:.0f} min left)",
                      flush=True)

    rows = summarize(read_csv(games_csv), delivered)
    with open(os.path.join(OUT_DIR, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{'min':>4s} {'agent':30s} {'score mean ± std':>20s} {'median':>8s} {'waves':>7s} {'lives':>6s} {'survived':>9s}")
    for r in rows:
        print(f"{r['minutes']:4g} {r['agent']:30s} {r['score_mean']:10.0f} ± {r['score_std']:7.0f} {r['score_median']:8.0f} "
              f"{r['waves_mean']:7.1f} {r['lives_lost_mean']:6.2f} {r['survived']:4d}/{r['games']}")
    print("(q-learning (5 training runs): the ± is the spread between the 5 training runs)")


if __name__ == "__main__":
    main()
