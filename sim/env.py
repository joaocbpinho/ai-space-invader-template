from typing import Any, Optional

from server.logic import SpaceInvaders

Action = Optional[dict[str, Any]]

DEFAULT_FPS = 30
START_LIVES = 3


class SpaceInvadersEnv:
    def __init__(self, fps: int = DEFAULT_FPS, max_frames: Optional[int] = None) -> None:
        """Creates the environment.

        Args:
            fps: Simulation frames per second (the server default is 30).
            max_frames: Frame limit per game; ``None`` plays until game over.
                The difficulty stops growing around wave 5, so a good agent
                can play for ever: set a limit when evaluating.
        """
        self.fps = fps
        self.dt = 1.0 / fps
        self.max_frames = max_frames
        self.game = SpaceInvaders(fps=fps)
        self.frames = 0

    def reset(self, seed: Optional[int] = None) -> dict[str, Any]:
        """Starts a new game; the seed fixes the sequence of alien dives."""
        self.game = SpaceInvaders(fps=self.fps, seed=seed)
        self.frames = 0
        return self.state()

    def state(self) -> dict[str, Any]:
        state = self.game.get_state()
        state["player_id"] = 1
        return state

    def step(self, action: Action) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        """Applies one action (or None) and advances one frame.

        Returns:
            The new state, whether the game ended (game over or frame limit),
            and the info: score, waves cleared, lives lost, frames, and
            whether the frame limit cut the game (``truncated``).
        """
        if action:
            kind = action.get("action")
            if kind == "move":
                direction = action.get("direction")
                if isinstance(direction, str):
                    self.game.move_player(direction)
            elif kind == "shoot":
                self.game.shoot_laser()
        self.game.update(self.dt)
        self.frames += 1

        truncated = self.max_frames is not None and self.frames >= self.max_frames and not self.game.game_over
        done = self.game.game_over or truncated
        return self.state(), done, self.info(truncated)

    def info(self, truncated: bool = False) -> dict[str, Any]:
        return {
            "score": self.game.score,
            "waves_cleared": self.game.wave - 1,
            "lives_lost": START_LIVES - self.game.lives,
            "frames": self.frames,
            "truncated": truncated,
        }
