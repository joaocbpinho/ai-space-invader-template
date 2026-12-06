"""Tabular Q-learning agent: state discretization, the Q-table and the server agent.

The state of the server (floats for 10-15 aliens) is summarized into five small
integers (see `features`), so that Q(s, a) fits in a table of 576 x 4 entries.
Training runs headless in `sim/train_q.py`; this module only holds the agent.
"""

import argparse
import asyncio
import os
from typing import Any, Optional

import numpy as np

from agents.base_agent import BaseAgent

Action = Optional[dict[str, Any]]

# --- State variables and their sizes (the Q-table shape, without the actions) ---
DX_CLIP = 3                    # dx of the nearest diver is clipped to -3..+3
NO_DIVER = 2 * DX_CLIP + 1     # = 7, extra value of dx_diver when nobody is diving
Y_HOMING = 3.0                 # above this height the diver still tracks the player (server/logic.py)
Y_NEAR = 1.5                   # below this there is almost no time to dodge
TARGET_TOL = 0.5               # |dx| <= tol: the formation target counts as "above"
STATE_SHAPE = (NO_DIVER + 1, 3, 4, 3, 2)   # 8 x 3 x 4 x 3 x 2 = 576 states

# --- Actions: the index is the column of the Q-table ---
WEST: Action = {"action": "move", "direction": "WEST"}
EAST: Action = {"action": "move", "direction": "EAST"}
SHOOT: Action = {"action": "shoot"}
ACTIONS: list[Action] = [None, WEST, EAST, SHOOT]
SHOOT_INDEX = 3


def _bin_y(y: float) -> int:
    """Height of the diver: 0 far (still homing), 1 medium, 2 near."""
    if y > Y_HOMING:
        return 0
    if y > Y_NEAR:
        return 1
    return 2


def features(state: dict[str, Any]) -> tuple[int, int, int, int, int]:
    """Discretizes the server state into (dx_diver, y_diver, other_side, dx_target, can_shoot)."""
    player_x = state["player_x"]
    divers = sorted((a for a in state["aliens"] if a["is_diving"]), key=lambda a: a["y"])
    formation = [a for a in state["aliens"] if not a["is_diving"]]

    # 1-2. Nearest diver = the lowest one (first to reach the player's row)
    if divers:
        nearest = divers[0]
        dx = int(np.clip(round(nearest["x"] - player_x), -DX_CLIP, DX_CLIP))
        dx_diver, y_diver = dx + DX_CLIP, _bin_y(nearest["y"])   # shift -3..3 to 0..6
    else:
        dx_diver, y_diver = NO_DIVER, 0

    # 3. Side of the other divers: 0 none, 1 left only, 2 right only, 3 both
    others = divers[1:]
    left = any(a["x"] < player_x for a in others)
    right = any(a["x"] >= player_x for a in others)
    other_side = int(left) + 2 * int(right)

    # 4. Formation target closest horizontally: 0 left, 1 above, 2 right
    targets = formation or divers          # fallback: everyone is diving
    if targets:
        d = min(targets, key=lambda a: abs(a["x"] - player_x))["x"] - player_x
        dx_target = 0 if d < -TARGET_TOL else (2 if d > TARGET_TOL else 1)
    else:
        dx_target = 1

    # 5. Shoot cooldown, read from the server's own list
    can_shoot = int(any(a["action"] == "shoot" for a in state["valid_actions"]))

    return (dx_diver, y_diver, other_side, dx_target, can_shoot)


def valid_mask(state: dict[str, Any]) -> np.ndarray:
    """Which of ACTIONS have an effect now: doing nothing always; moves and shoot from valid_actions."""
    mask = np.zeros(len(ACTIONS), dtype=bool)
    mask[0] = True
    for a in state["valid_actions"]:
        if a["action"] == "shoot":
            mask[3] = True
        elif a.get("direction") == "WEST":
            mask[1] = True
        elif a.get("direction") == "EAST":
            mask[2] = True
    return mask


class QAgent:
    """Tabular Q-learning over the discretized state of `features`.

    With ``mask_invalid`` the agent never picks an action without effect (shoot in
    cooldown, move into a wall), and the target max runs only over valid actions.
    """

    def __init__(self, alpha: float = 0.1, gamma: float = 0.99, mask_invalid: bool = False, seed: int = 0) -> None:
        self.alpha, self.gamma, self.mask_invalid = alpha, gamma, mask_invalid
        self.rng = np.random.default_rng(seed)
        self.Q = np.zeros(STATE_SHAPE + (len(ACTIONS),))     # 8x3x4x3x2 states x 4 actions

    def act(self, s: tuple, eps: float, mask: Optional[np.ndarray] = None) -> int:
        """Epsilon-greedy: a random action with probability eps, else the best (random tie-break)."""
        allowed = np.flatnonzero(mask) if (self.mask_invalid and mask is not None) else np.arange(len(ACTIONS))
        if self.rng.random() < eps:
            return int(self.rng.choice(allowed))
        q = self.Q[s][allowed]
        return int(self.rng.choice(allowed[q == q.max()]))

    def update(self, s: tuple, a: int, r: float, s2: tuple, terminal: bool, mask2: Optional[np.ndarray] = None) -> None:
        """Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a)); no future if terminal.

        `terminal` is True only at game over: a game cut by the frame limit is
        not terminal, its future still counts.
        """
        if terminal:
            target = r
        else:
            q2 = self.Q[s2][mask2] if (self.mask_invalid and mask2 is not None) else self.Q[s2]
            target = r + self.gamma * q2.max()
        self.Q[s + (a,)] += self.alpha * (target - self.Q[s + (a,)])

    def __call__(self, state: dict[str, Any]) -> Action:
        """Greedy policy on a server state (the policy interface of sim/evaluate.py)."""
        if state.get("game_over"):
            return None
        return ACTIONS[self.act(features(state), eps=0.0, mask=valid_mask(state))]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(path, Q=self.Q, alpha=self.alpha, gamma=self.gamma, mask_invalid=self.mask_invalid)

    @classmethod
    def load(cls, path: str, seed: int = 0) -> "QAgent":
        data = np.load(path)
        agent = cls(float(data["alpha"]), float(data["gamma"]), bool(data["mask_invalid"]), seed=seed)
        agent.Q = data["Q"]
        return agent


class QLearningAgent(BaseAgent):
    """Plays on the real server with a Q-table trained by sim/train_q.py."""

    def __init__(self, *args: Any, table: str, seed: int = 0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.policy = QAgent.load(table, seed=seed)

    async def deliberate(self) -> Action:
        if not self.current_state:
            return None
        return self.policy(self.current_state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tabular Q-learning agent")
    parser.add_argument("--table", "-t", type=str, required=True, help="Q-table (.npz) saved by sim/train_q.py")
    parser.add_argument("--seed", "-s", type=int, default=0, help="Seed of the tie-break between equal Q values")
    parser.add_argument("--uri", "-u", type=str, default="ws://localhost:8765/ws", help="Server WebSocket URI")
    args = parser.parse_args()
    asyncio.run(QLearningAgent(server_uri=args.uri, table=args.table, seed=args.seed).run())
