"""Hyper-parameter search for the tabular Q-learning agent, on the validation seeds (910-929; see sim/train_q.py).

Phase 1, sensitivity: from the base Config, change one hyper-parameter at a time,
with and without the mask of invalid actions.
Phase 2, random search: configurations drawn from the whole space (random points
cover each hyper-parameter better than a grid; Class 07, "Three Ways to Search").

Every configuration is trained with several training seeds. One row per training
run goes to <out>/runs.csv (default results/sweep) as soon as it finishes; a run already in that
file is skipped, so an interrupted sweep resumes where it stopped.

Usage:
    python -m sim.sweep --phase 1 --train-seeds 3
    python -m sim.sweep --phase 2 --configs 150 --train-seeds 3
"""

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from typing import Any

import numpy as np

from sim.train_q import Config, train, validate, write_log

OUT_DIR = "results/sweep"

# Phase 1: values tried for each hyper-parameter, the others at their base value.
SENSITIVITY: dict[str, list[Any]] = {
    "alpha": [0.05, 0.1, 0.3, 0.5],
    "alpha_end": [0.01, 0.001],      # linear decay of the step size from alpha (None = constant)
    "gamma": [0.9, 0.95, 0.99],
    "eps_end": [0.01, 0.05, 0.1],
    "episode_minutes": [2.0, 5.0, 10.0],
    "life_penalty": [0.0, 50.0, 100.0, 300.0],
}
SEARCH_SEED = 12345   # seed of the random search draws, so phase 2 is reproducible


def config_id(cfg: Config) -> str:
    """Name of a configuration, without the training seed."""
    decay = "" if cfg.alpha_end is None else f"-{cfg.alpha_end:g}"
    return (f"a{cfg.alpha:g}{decay}_g{cfg.gamma:g}_e{cfg.eps_end:g}_m{cfg.episode_minutes:g}"
            f"_p{cfg.life_penalty:g}_k{int(cfg.mask_invalid)}")


def phase1_configs() -> list[tuple[str, Config]]:
    configs: dict[str, Config] = {}
    for mask in (False, True):
        base = Config(mask_invalid=mask)
        configs[config_id(base)] = base
        for name, values in SENSITIVITY.items():
            for value in values:
                cfg = replace(base, **{name: value})
                configs[config_id(cfg)] = cfg
    return [("1", cfg) for cfg in configs.values()]


def phase2_configs(n: int) -> list[tuple[str, Config]]:
    """Draws n configurations: step size and exploration on a log scale, the horizon 1/(1-gamma) on a log scale."""
    rng = np.random.default_rng(SEARCH_SEED)
    configs = []
    for _ in range(n):
        alpha = round(float(10 ** rng.uniform(np.log10(0.03), np.log10(0.6))), 3)
        decay = bool(rng.integers(2))   # half of the draws decay alpha to 1/3 .. 1/100 of its start
        alpha_end = round(alpha * float(10 ** -rng.uniform(0.5, 2.0)), 5) if decay else None
        cfg = Config(
            alpha=alpha,
            alpha_end=alpha_end,
            gamma=round(float(1 - 10 ** rng.uniform(np.log10(0.005), np.log10(0.1))), 4),
            eps_end=round(float(10 ** rng.uniform(np.log10(0.005), np.log10(0.15))), 3),
            episode_minutes=float(rng.choice([2.0, 5.0, 10.0])),
            life_penalty=round(float(rng.uniform(0.0, 400.0)), 0),
            mask_invalid=bool(rng.integers(2)),
        )
        configs.append(("2", cfg))
    return configs


def run_one(phase: str, cfg: Config, out_dir: str) -> dict[str, Any]:
    """Trains one configuration with one training seed and validates its best checkpoint and its final table.

    The `val_*` columns are the best checkpoint (the table kept); `final_*` the last
    table, to show how much the choice of the stopping point matters.
    """
    start = time.perf_counter()
    agent, best, log, curve = train(cfg)
    train_s = time.perf_counter() - start
    name = f"{config_id(cfg)}_s{cfg.seed}"
    agent.save(os.path.join(out_dir, "tables", name + ".npz"))
    best.save(os.path.join(out_dir, "tables", name + "_best.npz"))
    write_log(os.path.join(out_dir, "logs", name + "_log.csv"), log)
    write_log(os.path.join(out_dir, "logs", name + "_curve.csv"), curve)
    ckpt = np.array([c["ckpt_score"] for c in curve])
    final = {k.replace("val_", "final_"): v for k, v in validate(agent).items()}
    row = {"phase": phase, "config": config_id(cfg), **asdict(cfg),
           "episodes": len(log),
           "ckpt_best_score": float(ckpt.max()),
           "ckpt_last3_score": float(ckpt[-3:].mean()),     # stability at the end of training
           "ckpt_std_score": float(ckpt[len(ckpt) // 2:].std()),   # oscillation in the second half
           "states_visited": int((agent.Q != 0).any(axis=-1).sum()),
           **validate(best), **final,
           "train_s": round(train_s, 1), "total_s": round(time.perf_counter() - start, 1)}
    return row


def done_runs(runs_csv: str) -> set[tuple[str, int]]:
    if not os.path.exists(runs_csv):
        return set()
    with open(runs_csv, newline="") as f:
        return {(r["config"], int(r["seed"])) for r in csv.DictReader(f)}


def append_row(runs_csv: str, row: dict[str, Any]) -> None:
    new = not os.path.exists(runs_csv)
    with open(runs_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hyper-parameter sweep of the Q-learning agent")
    parser.add_argument("--phase", choices=["1", "2"], required=True)
    parser.add_argument("--configs", type=int, default=150, help="Phase 2: number of random configurations")
    parser.add_argument("--train-seeds", type=int, default=3, help="Training seeds per configuration (0, 1, ...)")
    parser.add_argument("--budget", type=int, default=Config.budget_frames, help="Training frames per run")
    parser.add_argument("--jobs", type=int, default=os.cpu_count(), help="Parallel processes")
    parser.add_argument("--out", type=str, default=OUT_DIR, help="Folder of runs.csv, tables/ and logs/")
    args = parser.parse_args()

    configs = phase1_configs() if args.phase == "1" else phase2_configs(args.configs)
    runs_csv = os.path.join(args.out, "runs.csv")
    skip = done_runs(runs_csv)
    tasks = [(phase, replace(cfg, seed=seed, budget_frames=args.budget))
             for phase, cfg in configs for seed in range(args.train_seeds)
             if (config_id(cfg), seed) not in skip]
    os.makedirs(args.out, exist_ok=True)
    print(f"Phase {args.phase}: {len(configs)} configurations x {args.train_seeds} seeds, "
          f"{len(tasks)} runs to do ({len(configs) * args.train_seeds - len(tasks)} already done), {args.jobs} processes",
          flush=True)

    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_one, phase, cfg, args.out) for phase, cfg in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            try:
                row = future.result()
            except Exception as e:   # one failed run must not stop a sweep of hours; it is retried on the next start
                print(f"[{i}/{len(tasks)}] run failed: {e!r}", flush=True)
                continue
            append_row(runs_csv, row)
            elapsed = time.perf_counter() - start
            eta = elapsed / i * (len(tasks) - i)
            print(f"[{i}/{len(tasks)}] {row['config']} s{row['seed']}: val score {row['val_score_mean']:.0f} "
                  f"± {row['val_score_std']:.0f}  ({elapsed / 60:.0f} min, ~{eta / 60:.0f} min left)", flush=True)
    print(f"Done in {(time.perf_counter() - start) / 60:.1f} min. Results: {runs_csv}")


if __name__ == "__main__":
    main()
