import argparse
import csv
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Optional

import numpy as np

from agents.heuristic_agent import HeuristicPolicy
from sim.env import DEFAULT_FPS, SpaceInvadersEnv

Policy = Callable[[dict[str, Any]], Optional[dict[str, Any]]]


class RandomPolicy:
    """The dummy agent's rule (agents/dummy_agent.py): a valid action or nothing, uniformly."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def __call__(self, state: dict[str, Any]) -> Optional[dict[str, Any]]:
        choices = [*state["valid_actions"], None]
        return choices[int(self.rng.integers(len(choices)))]


# name -> factory(seed) -> policy. Add the learned agents here.
AGENTS: dict[str, Callable[[int], Policy]] = {
    "random": lambda seed: RandomPolicy(seed),
    "heuristic": lambda seed: HeuristicPolicy(),
}

FIELDS = ["agent", "seed", "score", "waves_cleared", "lives_lost", "frames", "minutes", "survived"]


def run_game(agent: str, seed: int, max_frames: Optional[int]) -> dict[str, Any]:
    """Plays one game of `agent` with game seed `seed`; returns its result row."""
    env = SpaceInvadersEnv(max_frames=max_frames)
    policy = AGENTS[agent](seed)
    state = env.reset(seed)
    done = False
    info = env.info()
    while not done:
        state, done, info = env.step(policy(state))
    return {
        "agent": agent,
        "seed": seed,
        "score": info["score"],
        "waves_cleared": info["waves_cleared"],
        "lives_lost": info["lives_lost"],
        "frames": info["frames"],
        "minutes": round(info["frames"] / DEFAULT_FPS / 60, 2),
        "survived": info["truncated"],
    }


def summarize(rows: list[dict[str, Any]], agents: list[str]) -> None:
    print(f"\n{'agent':18s} {'n':>4s} {'score mean ± std':>20s} {'median':>8s} {'min':>7s} {'max':>7s} "
          f"{'waves':>7s} {'lives lost':>10s} {'survived':>9s}")
    for agent in agents:
        r = [row for row in rows if row["agent"] == agent]
        score = np.array([row["score"] for row in r])
        waves = np.array([row["waves_cleared"] for row in r])
        lost = np.array([row["lives_lost"] for row in r])
        alive = sum(row["survived"] for row in r)
        print(f"{agent:18s} {len(r):4d} {score.mean():11.1f} ± {score.std(ddof=1) if len(r) > 1 else 0:7.1f} "
              f"{np.median(score):8.0f} {score.min():7d} {score.max():7d} {waves.mean():7.1f} "
              f"{lost.mean():10.2f} {alive:4d}/{len(r):<4d}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless evaluation of Space Invaders agents")
    parser.add_argument("--agents", nargs="+", default=list(AGENTS), choices=list(AGENTS), help="Agents to evaluate")
    parser.add_argument("--seeds", nargs=2, type=int, default=[1000, 30], metavar=("FIRST", "COUNT"),
                        help="Game seeds FIRST, FIRST+1, ... (keep test seeds apart from training seeds)")
    parser.add_argument("--minutes", type=float, default=360.0,
                        help="Every game plays until the 3 lives are lost; this is only a safety cap in minutes "
                             "of game time, for an agent that never dies (0 = no cap)")
    parser.add_argument("--jobs", type=int, default=os.cpu_count(), help="Parallel processes")
    parser.add_argument("--out", type=str, default="results/evaluation.csv", help="CSV with one row per game")
    args = parser.parse_args()

    max_frames = int(args.minutes * 60 * DEFAULT_FPS) if args.minutes > 0 else None
    seeds = range(args.seeds[0], args.seeds[0] + args.seeds[1])
    tasks = [(agent, seed) for agent in args.agents for seed in seeds]
    cap = f"safety cap {args.minutes:g} min of game time" if max_frames else "no cap"
    print(f"{len(tasks)} games ({len(args.agents)} agents x {len(seeds)} seeds), "
          f"until game over ({cap}), {args.jobs} processes")

    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_game, agent, seed, max_frames) for agent, seed in tasks]
        rows = []
        for i, future in enumerate(futures, 1):
            rows.append(future.result())
            print(f"\r{i}/{len(tasks)} games", end="", flush=True)
    print(f"  ({time.perf_counter() - start:.1f} s)")

    summarize(rows, args.agents)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults: {args.out}")


if __name__ == "__main__":
    main()
