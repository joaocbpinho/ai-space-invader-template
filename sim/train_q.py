"""Headless training of the tabular Q-learning agent (agents/q_agent.py).

Seeds (never mixed):
    training games    0-899    drawn with replacement by the training rng
    checkpoint games  900-904  pick the best Q-table inside one training run
    validation games  910-929  compare configurations (sim/sweep.py)
    test games        1000+    final comparison only (sim/evaluate.py)

The training budget is fixed in frames, not in episodes, so that configurations
with longer episodes do not get more training.

Training is not monotone (Class 13, "DQN: the Numbers"): the greedy policy is
evaluated every `eval_every` frames on the checkpoint games; that is the learning
curve, and the best of these checkpoints is kept.

Usage:
    python -m sim.train_q --seed 0 --out results/q_seed0
"""

import argparse
import csv
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np

from agents.q_agent import ACTIONS, SHOOT_INDEX, QAgent, features, valid_mask
from sim.env import DEFAULT_FPS, SpaceInvadersEnv

TRAIN_SEEDS = (0, 900)          # [first, last) game seeds used for training
CHECKPOINT_SEEDS = range(900, 905)
VALIDATION_SEEDS = range(910, 930)


@dataclass
class Config:
    alpha: float = 0.1             # step size at the start of training
    alpha_end: Optional[float] = None   # step size at the end (linear decay); None keeps alpha constant
    gamma: float = 0.99            # discount (30 decisions per second)
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_frac: float = 0.6          # fraction of the budget over which eps decays linearly
    episode_minutes: float = 2.0   # frame limit of one training game, in minutes of game time
    life_penalty: float = 100.0    # reward = delta score - life_penalty * delta lives lost
    mask_invalid: bool = False     # never choose an action without effect
    budget_frames: int = 1_500_000
    eval_every: int = 100_000      # frames between two checkpoints of the greedy policy
    eval_minutes: float = 5.0      # length of a checkpoint game
    seed: int = 0                  # training seed: agent rng (eps, tie-break) and game seeds


def reward(prev: dict[str, Any], new: dict[str, Any], life_penalty: float) -> float:
    """Change of score (+10 alien, +100 wave, -10 alien at the bottom, back to checkpoint on death) minus a life penalty."""
    return (new["score"] - prev["score"]) - life_penalty * (new["lives_lost"] - prev["lives_lost"])


def epsilon(cfg: Config, frames_done: int) -> float:
    """Linear decay from eps_start to eps_end over eps_frac of the budget, then constant."""
    progress = frames_done / (cfg.eps_frac * cfg.budget_frames)
    return max(cfg.eps_end, cfg.eps_start - (cfg.eps_start - cfg.eps_end) * progress)


def step_size(cfg: Config, frames_done: int) -> float:
    """Linear decay from alpha to alpha_end over the whole budget (Q-learning converges if alpha shrinks)."""
    if cfg.alpha_end is None:
        return cfg.alpha
    return cfg.alpha + (cfg.alpha_end - cfg.alpha) * min(1.0, frames_done / cfg.budget_frames)


def play(policy, seed: int, minutes: float) -> dict[str, Any]:
    """One greedy game on game seed `seed`, capped at `minutes` of game time."""
    env = SpaceInvadersEnv(max_frames=int(minutes * 60 * DEFAULT_FPS))
    state = env.reset(seed)
    info, shots, done = env.info(), 0, False
    while not done:
        action = policy(state)
        shots += int(action is not None and action.get("action") == "shoot" and valid_mask(state)[SHOOT_INDEX])
        state, done, info = env.step(action)
    return {**info, "shots": shots}


def greedy_copy(agent: QAgent) -> QAgent:
    """A frozen copy of the agent for evaluation; its own tie-break rng keeps training reproducible."""
    copy = QAgent(agent.alpha, agent.gamma, agent.mask_invalid, seed=0)
    copy.Q = agent.Q.copy()
    return copy


def checkpoint(agent: QAgent, cfg: Config) -> dict[str, float]:
    games = [play(greedy_copy(agent), seed, cfg.eval_minutes) for seed in CHECKPOINT_SEEDS]
    return {"score": float(np.mean([g["score"] for g in games])),
            "lives_lost": float(np.mean([g["lives_lost"] for g in games]))}


def train(cfg: Config) -> tuple[QAgent, QAgent, list[dict[str, Any]], list[dict[str, Any]]]:
    """Trains one agent until the frame budget is spent.

    Returns the final agent, the best checkpoint (highest score on the checkpoint
    games, fewer lives lost on a tie), one log row per episode and one row per checkpoint.
    """
    agent = QAgent(cfg.alpha, cfg.gamma, cfg.mask_invalid, seed=cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    episode_frames = int(cfg.episode_minutes * 60 * DEFAULT_FPS)
    env = SpaceInvadersEnv()
    log: list[dict[str, Any]] = []
    curve: list[dict[str, Any]] = []
    best, best_key = greedy_copy(agent), (-np.inf, 0.0)
    frames_done, next_eval, episode = 0, cfg.eval_every, 0
    while frames_done < cfg.budget_frames:
        eps = epsilon(cfg, frames_done)
        agent.alpha = step_size(cfg, frames_done)
        env.max_frames = min(episode_frames, cfg.budget_frames - frames_done)   # the last game ends on budget
        game_seed = int(rng.integers(*TRAIN_SEEDS))
        state = env.reset(game_seed)
        s, mask, info = features(state), valid_mask(state), env.info()
        ret, shots, done = 0.0, 0, False
        while not done:
            a = agent.act(s, eps, mask)
            shots += int(a == SHOOT_INDEX and mask[SHOOT_INDEX])
            state, done, new = env.step(ACTIONS[a])
            r = reward(info, new, cfg.life_penalty)
            s2, mask2 = features(state), valid_mask(state)
            agent.update(s, a, r, s2, terminal=done and not new["truncated"], mask2=mask2)
            s, mask, info, ret = s2, mask2, new, ret + r
        frames_done += info["frames"]
        log.append({"episode": episode, "game_seed": game_seed, "eps": round(eps, 4), "alpha": round(agent.alpha, 5),
                    "return": ret, "score": info["score"], "waves_cleared": info["waves_cleared"],
                    "lives_lost": info["lives_lost"], "frames": info["frames"], "shots": shots,
                    "truncated": info["truncated"], "frames_done": frames_done})
        episode += 1
        if frames_done >= next_eval or frames_done >= cfg.budget_frames:
            result = checkpoint(agent, cfg)
            curve.append({"frames_done": frames_done, "episode": episode, "eps": round(eps, 4),
                          "alpha": round(agent.alpha, 5), "ckpt_score": result["score"],
                          "ckpt_lives_lost": result["lives_lost"]})
            key = (result["score"], -result["lives_lost"])
            if key > best_key:
                best, best_key = greedy_copy(agent), key
            next_eval += cfg.eval_every
    agent.alpha = cfg.alpha
    best.alpha = cfg.alpha
    return agent, best, log, curve


def validate(agent: QAgent, seeds=VALIDATION_SEEDS, minutes: float = 10.0) -> dict[str, float]:
    """Mean and spread of the greedy policy over the validation seeds."""
    games = [play(agent, seed, minutes) for seed in seeds]
    score = np.array([g["score"] for g in games], dtype=float)
    waves = np.array([g["waves_cleared"] for g in games], dtype=float)
    frames = np.array([g["frames"] for g in games], dtype=float)
    return {
        "val_score_mean": score.mean(),
        "val_score_std": score.std(ddof=1),
        "val_waves_mean": waves.mean(),
        "val_lives_lost_mean": float(np.mean([g["lives_lost"] for g in games])),
        "val_survived": int(sum(g["truncated"] for g in games)),
        "val_shots_per_min": float(np.sum([g["shots"] for g in games]) / (frames.sum() / DEFAULT_FPS / 60)),
        "val_frames_per_wave": float(frames.sum() / max(waves.sum(), 1.0)),
    }


def write_log(path: str, log: list[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the tabular Q-learning agent headless")
    for name, value in asdict(Config()).items():
        if isinstance(value, bool):
            kind = lambda v: v.lower() in ("1", "true", "yes")   # noqa: E731
        elif value is None:
            kind = float
        else:
            kind = type(value)
        parser.add_argument(f"--{name.replace('_', '-')}", type=kind, default=value)
    parser.add_argument("--out", type=str, default="results/q_seed0",
                        help="Prefix of the tables (.npz, _best.npz), the episode log and the learning curve")
    args = parser.parse_args()
    cfg = Config(**{k: getattr(args, k) for k in asdict(Config())})

    start = time.perf_counter()
    agent, best, log, curve = train(cfg)
    print(f"Trained {len(log)} episodes, {log[-1]['frames_done']} frames in {time.perf_counter() - start:.0f} s")
    agent.save(args.out + ".npz")
    best.save(args.out + "_best.npz")
    write_log(args.out + "_log.csv", log)
    write_log(args.out + "_curve.csv", curve)
    for name, a in (("final", agent), ("best", best)):
        print(f"-- {name} table on the validation seeds")
        for key, value in validate(a).items():
            print(f"   {key:22s} {value:10.2f}")
    print(f"Saved {args.out}.npz, _best.npz, _log.csv and _curve.csv")


if __name__ == "__main__":
    main()
