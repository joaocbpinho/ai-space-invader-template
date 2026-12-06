"""Final selection of the Q-learning configuration, on the validation seeds only (910-929).

1. Finalists: the top `--top` configurations of the sweep (mean validation score of
   training seeds 0-2, fewer lives lost on a tie) plus the base configuration.
   The list is frozen in results/finalists/finalists.txt on the first run.
2. Training seeds up to `--train-seeds` (default 5) are completed with sim.sweep.run_one;
   the runs already in results/sweep/runs.csv are reused.
3. The best table of every (configuration, training seed) plays the validation seeds
   with 60-minute games (the 10-minute games saturate near the score ceiling).
4. Winner, rule fixed before looking at the results (D1): highest mean score over the
   training seeds; if the runner-up is within one standard deviation (between training
   seeds), the one with the smaller standard deviation. The agent's table is the best
   of the winner's training seeds on the same validation games.

The test seeds (1000+) are not used here.

Usage:
    python -m sim.finalists --top 10 --train-seeds 5
"""

import argparse
import csv
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields, replace
from typing import Any

import numpy as np

from agents.q_agent import QAgent
from sim.sweep import OUT_DIR as SWEEP_DIR
from sim.sweep import append_row, config_id, done_runs, run_one
from sim.train_q import VALIDATION_SEEDS, Config, play

OUT_DIR = "results/finalists"
BASE = Config()   # alpha 0.1 constant, gamma 0.99, eps_end 0.05, 2 min, P 100, no mask
GAME_MINUTES = 60.0


def config_from_row(row: dict[str, str]) -> Config:
    """Rebuilds a Config from a line of runs.csv."""
    values: dict[str, Any] = {}
    for f in fields(Config):
        raw = row[f.name]
        if f.name == "alpha_end":
            values[f.name] = None if raw == "" else float(raw)
        elif f.name == "mask_invalid":
            values[f.name] = raw == "True"
        elif f.name in ("budget_frames", "eval_every", "seed"):
            values[f.name] = int(raw)
        else:
            values[f.name] = float(raw)
    return Config(**values)


def select_finalists(runs: list[dict[str, str]], top: int) -> list[str]:
    by_config: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in runs:
        if int(r["seed"]) < 3:
            by_config[r["config"]].append(r)
    ranked = sorted(by_config, key=lambda c: (-np.mean([float(r["val_score_mean"]) for r in by_config[c]]),
                                              np.mean([float(r["val_lives_lost_mean"]) for r in by_config[c]])))
    chosen = ranked[:top]
    if config_id(BASE) not in chosen:
        chosen.append(config_id(BASE))
    return chosen


def play_table(config: str, seed: int, game_seed: int) -> dict[str, Any]:
    agent = QAgent.load(os.path.join(SWEEP_DIR, "tables", f"{config}_s{seed}_best.npz"))
    g = play(agent, game_seed, GAME_MINUTES)
    return {"config": config, "train_seed": seed, "game_seed": game_seed, "score": g["score"],
            "waves_cleared": g["waves_cleared"], "lives_lost": g["lives_lost"], "survived": g["truncated"],
            "frames": g["frames"], "shots": g["shots"]}


def read_csv(path: str) -> list[dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose the final Q-learning configuration on the validation seeds")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--train-seeds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    runs_csv = os.path.join(SWEEP_DIR, "runs.csv")
    runs = read_csv(runs_csv)

    # 1. Finalists, frozen on the first run
    frozen = os.path.join(OUT_DIR, "finalists.txt")
    if os.path.exists(frozen):
        finalists = open(frozen).read().split()
    else:
        finalists = select_finalists(runs, args.top)
        with open(frozen, "w") as f:
            f.write("\n".join(finalists) + "\n")
    print(f"{len(finalists)} finalists:\n  " + "\n  ".join(finalists), flush=True)

    # 2. Missing training seeds
    configs = {r["config"]: config_from_row(r) for r in runs if r["config"] in finalists}
    have = done_runs(runs_csv)
    todo = [replace(configs[c], seed=s) for c in finalists for s in range(args.train_seeds) if (c, s) not in have]
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        if todo:
            print(f"Training {len(todo)} missing runs", flush=True)
            futures = [pool.submit(run_one, "F", cfg, SWEEP_DIR) for cfg in todo]
            for i, future in enumerate(as_completed(futures), 1):
                row = future.result()
                append_row(runs_csv, row)
                print(f"  [{i}/{len(todo)}] {row['config']} s{row['seed']} ({(time.perf_counter() - start) / 60:.0f} min)",
                      flush=True)

        # 3. 60-minute validation games, resumable
        games_csv = os.path.join(OUT_DIR, "validation_games.csv")
        done = {(r["config"], int(r["train_seed"]), int(r["game_seed"])) for r in read_csv(games_csv)}
        tasks = [(c, s, g) for c in finalists for s in range(args.train_seeds) for g in VALIDATION_SEEDS
                 if (c, s, g) not in done]
        print(f"Playing {len(tasks)} validation games of {GAME_MINUTES:g} min", flush=True)
        futures = [pool.submit(play_table, *t) for t in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            append_row(games_csv, future.result())
            if i % 50 == 0 or i == len(tasks):
                print(f"  [{i}/{len(tasks)}] games ({(time.perf_counter() - start) / 60:.0f} min)", flush=True)

    # 4. Summary and winner (rule D1)
    games = read_csv(games_csv)
    per_table: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for g in games:
        if int(g["train_seed"]) < args.train_seeds:
            per_table[(g["config"], int(g["train_seed"]))].append(g)
    summary = []
    for c in finalists:
        tables = [per_table[(c, s)] for s in range(args.train_seeds)]
        means = np.array([np.mean([float(g["score"]) for g in t]) for t in tables])
        lives = np.mean([float(g["lives_lost"]) for t in tables for g in t])
        survived = sum(g["survived"] == "True" for t in tables for g in t)
        best_seed = int(np.argmax(means))
        summary.append({"config": c, "score_mean": means.mean(), "score_std_between_seeds": means.std(ddof=1),
                        "lives_lost_mean": lives, "survived": survived, "games": sum(len(t) for t in tables),
                        "best_seed": best_seed, "best_seed_score": means[best_seed]})
    summary.sort(key=lambda r: (-r["score_mean"], r["lives_lost_mean"]))
    first, second = summary[0], summary[1]
    winner = second if (first["score_mean"] - second["score_mean"] < first["score_std_between_seeds"]
                        and second["score_std_between_seeds"] < first["score_std_between_seeds"]) else first
    with open(os.path.join(OUT_DIR, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"\n{'config':42s} {'score (60 min)':>18s} {'lives':>6s} {'survived':>9s}")
    for r in summary:
        print(f"{r['config']:42s} {r['score_mean']:9.0f} ± {r['score_std_between_seeds']:6.0f} "
              f"{r['lives_lost_mean']:6.2f} {r['survived']:4d}/{r['games']}")
    table = os.path.join(SWEEP_DIR, "tables", f"{winner['config']}_s{winner['best_seed']}_best.npz")
    with open(os.path.join(OUT_DIR, "winner.txt"), "w") as f:
        f.write(f"{winner['config']}\n{table}\n")
    print(f"\nWinner (rule D1): {winner['config']}\nAgent table: {table}")


if __name__ == "__main__":
    main()
