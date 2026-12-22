import argparse
import asyncio
from typing import Any, Optional

from agents.base_agent import BaseAgent

Action = Optional[dict[str, Any]]

LOCK_Y = 3.0       # below this height a diver stops tracking the player 
SAFE_MARGIN = 1.01  # a landing point closer than this to a column is unsafe; above 1 so the next column always is

LASER_START_Y = 1.0     
LASER_STEP = 8.0 / 30   # the laser climbs 8 cells/s
HIT_DISTANCE = 0.8      # laser-alien distance that kills 

WEST: Action = {"action": "move", "direction": "WEST"}
EAST: Action = {"action": "move", "direction": "EAST"}
SHOOT: Action = {"action": "shoot"}


class HeuristicPolicy:
    """Scripted policy. Keeps the previous alien positions to predict landings."""

    def __init__(self) -> None:
        self.prev: dict[int, tuple[float, float]] = {}

    def reset(self) -> None:
        self.prev = {}

    def velocity(self, alien: dict[str, Any]) -> Optional[tuple[float, float]]:
        """How much the alien moved since the previous frame (dx, dy), or None if unknown."""
        prev = self.prev.get(alien["index"])
        if prev is None:
            return None
        dx = alien["x"] - prev[0]
        dy = alien["y"] - prev[1]
        # Only trust a small downward step: a reset or a new wave reuses indices.
        if -1.0 < dy < 0.0:
            return dx, dy
        return None

    def landing_x(self, alien: dict[str, Any]) -> float:
        """Predicted x where a locked diver reaches y = 0.

        Below LOCK_Y the diver flies a straight line to its target, so the
        displacement since the previous frame extends to the ground.
        """
        v = self.velocity(alien)
        if v is None:
            return alien["x"]
        dx, dy = v
        return alien["x"] + dx / -dy * alien["y"]

    def shot_hits(self, alien: dict[str, Any], player_x: float) -> bool:
        """
        Checks if a shot fired by the player would hit the given alien.

        Moves the laser (up) and the alien (along its last step) one frame
        at a time until the alien reaches the ground, and checks whether
        they come closer than HIT_DISTANCE.
        """
        v = self.velocity(alien)
        if v is None:
            return False
        dx, dy = v
        ax, ay = alien["x"], alien["y"]
        laser_y = LASER_START_Y
        while ay > 0.0:
            laser_y += LASER_STEP
            ax += dx
            ay += dy
            if (ax - player_x) ** 2 + (ay - laser_y) ** 2 < HIT_DISTANCE**2:
                return True
        return False

    def threats(self, aliens: list[dict[str, Any]]) -> list[float]:
        """Landing x of every diver that already locked its target."""
        return [self.landing_x(a) for a in aliens if a["is_diving"] and a["y"] < LOCK_Y]

    @staticmethod
    def danger(column: float, landings: list[float]) -> float:
        """Distance from a column to the closest landing point (inf if none)."""
        # Rounded: landings are whole columns up to float error, which must not decide a dodge.
        return min((round(abs(lx - column), 6) for lx in landings), default=float("inf"))

    def __call__(self, state: dict[str, Any]) -> Action:
        if state.get("game_over"):
            self.reset()
            return None

        px = state["player_x"]
        width = state["width"]
        aliens = state["aliens"]
        valid = state["valid_actions"]
        can_shoot = any(a["action"] == "shoot" for a in valid)
        can_west = px > 0.0
        can_east = px < width - 1.0

        landings = self.threats(aliens)
        divers = [a for a in aliens if a["is_diving"]]
        # Uses the previous positions, so it must come before self.prev is updated.
        shot_would_hit = can_shoot and any(self.shot_hits(a, px) for a in divers)
        self.prev = {a["index"]: (a["x"], a["y"]) for a in aliens}

        # 1. Dodge
        if self.danger(px, landings) < SAFE_MARGIN:
            options = []
            if can_west:
                options.append((self.danger(px - 1.0, landings), abs(px - 1.0 - width / 2), WEST))
            if can_east:
                options.append((self.danger(px + 1.0, landings), abs(px + 1.0 - width / 2), EAST))
            if options:
                # Safest side first; on a tie, the side closer to the centre (away from walls).
                options.sort(key=lambda o: (-min(o[0], SAFE_MARGIN), o[1]))
                return options[0][2]

        # 2. Shoot, saving the shot for the divers: with no diver, shoot the
        # formation; with divers, shoot only when the laser will hit one, else wait still.
        if can_shoot and (not divers or shot_would_hit):
            return SHOOT
        if divers:
            return None

        # 3. Position under the nearest alien in formation
        formation = [a for a in aliens if not a["is_diving"]]
        if formation:
            target = min(formation, key=lambda a: abs(a["x"] - px))["x"]
            if target < px - 0.5 and can_west and self.danger(px - 1.0, landings) >= SAFE_MARGIN:
                return WEST
            if target > px + 0.5 and can_east and self.danger(px + 1.0, landings) >= SAFE_MARGIN:
                return EAST
        return None


class HeuristicAgent(BaseAgent):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.policy = HeuristicPolicy()

    async def deliberate(self) -> Action:
        if not self.current_state:
            return None
        return self.policy(self.current_state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Heuristic (scripted) agent")
    parser.add_argument("--uri", "-u", type=str, default="ws://localhost:8765/ws", help="Server WebSocket URI")
    args = parser.parse_args()
    asyncio.run(HeuristicAgent(server_uri=args.uri).run())
