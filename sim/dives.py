"""Failure analysis: how every dive ends, and the situations in which the delivered agent dies.

1. Outcome of the dives (shot down, reached the ground, hit the player) of the
   delivered agent and of the heuristic, on 10-minute games of 50 test seeds.
2. The 60-minute test games in which the delivered agent lost a life are replayed.
   Each dive is described at the moment its target is fixed (y <= 3), and the death
   rate is counted per situation.

It only explains the final test (results/final_test/games.csv); nothing is chosen with it.

Usage:
    python -m sim.dives
"""

import os
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from agents.q_agent import Y_HOMING
from sim.env import DEFAULT_FPS, SpaceInvadersEnv
from sim.final_test import OUT_DIR, make_policy, winner
from sim.finalists import read_csv

OUTCOME_SEEDS = range(1000, 1050)


def dives(agent: str, config: str, game_seed: int, minutes: float) -> list[dict[str, Any]]:
    """One row per dive. There is never more than one diver in the air, so dives do not overlap."""
    env = SpaceInvadersEnv(max_frames=int(minutes * 60 * DEFAULT_FPS))
    policy = make_policy(agent, config, game_seed)
    state, done = env.reset(game_seed), False
    rows: list[dict[str, Any]] = []
    dive: dict[str, Any] | None = None
    while not done:
        diver = next((a for a in state["aliens"] if a["is_diving"]), None)
        if diver and dive is None:
            dive = {"index": diver["index"], "wave": state["wave"], "lives": state["lives"], "locked": False}
        if diver and dive and not dive["locked"] and diver["y"] <= Y_HOMING:
            dive.update(locked=True, player_x=int(state["player_x"]), dx=round(diver["x"] - state["player_x"]),
                        can_shoot=any(a["action"] == "shoot" for a in state["valid_actions"]))
        state, done, _ = env.step(policy(state))
        if dive and not any(a["is_diving"] and a["index"] == dive["index"] for a in state["aliens"]):
            alive = state["wave"] == dive["wave"] and any(a["index"] == dive["index"] for a in state["aliens"])
            dive["outcome"] = "death" if state["lives"] < dive["lives"] else "ground" if alive else "shot"
            rows.append(dive)
            dive = None
    return rows


def death_rates(rows: list[dict[str, Any]], name: str, key: Callable[[dict[str, Any]], Any]) -> None:
    total = Counter(key(r) for r in rows)
    deaths = Counter(key(r) for r in rows if r["outcome"] == "death")
    print(f"\n{name:22s} {'dives':>8s} {'deaths':>7s} {'per 1000':>9s}")
    for k in sorted(total):
        print(f"{k!s:22s} {total[k]:8d} {deaths[k]:7d} {1000 * deaths[k] / total[k]:9.2f}")


def main() -> None:
    config, delivered = winner()
    games = [g for g in read_csv(os.path.join(OUT_DIR, "games.csv"))
             if g["agent"] == delivered and float(g["minutes"]) == 60.0 and int(g["lives_lost"]) > 0]
    with ProcessPoolExecutor() as pool:
        for agent in (delivered, "heuristic"):
            futures = [pool.submit(dives, agent, config, s, 10.0) for s in OUTCOME_SEEDS]
            count = Counter(r["outcome"] for f in futures for r in f.result())
            print(f"{agent:10s} {count.total()} dives:",
                  ", ".join(f"{k} {v} ({100 * v / count.total():.1f}%)" for k, v in count.most_common()))

        futures = [pool.submit(dives, delivered, config, int(g["game_seed"]), 60.0) for g in games]
        rows = [r for f in futures for r in f.result()]
    locked = [r for r in rows if r["locked"]]
    print(f"\n{len(games)} games of 60 min with a lost life: {len(rows)} dives, "
          f"{sum(r['outcome'] == 'death' for r in rows)} deaths, "
          f"{sum(r['outcome'] == 'death' for r in locked)} of them after the target is fixed ({len(locked)} dives)")
    death_rates(locked, "shot ready", lambda r: r["can_shoot"])
    death_rates(locked, "dx (diver - player)", lambda r: r["dx"])
    death_rates(locked, "player column", lambda r: r["player_x"])


if __name__ == "__main__":
    main()
