"""
BilliardsEnv: Gymnasium Environment Wrapper for AI-Billiards.

This module provides the RL interface layer that wraps BilliardsPhysics,
exposing the standard Gymnasium API (reset/step/render) for use with
reinforcement learning algorithms.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Dict, Any, Optional
import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.billiards_physics import BilliardsPhysics


class BilliardsEnv(gym.Env):
    """
    Gymnasium environment for billiards physics simulation.

    The environment wraps BilliardsPhysics and provides:
    - Observation: (x, y, vx, vy) for both cue ball and object ball (8D)
    - Action: (dx, dy) impulse direction and magnitude scaled to [0, 20] N*s
    - Reward: Negative distance between balls (encourages hitting object ball)

    Attributes:
        observation_space: Box(8,) - positions and velocities of both balls
        action_space: Box(2,) - impulse direction (normalized to [-1, 1])
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode: Optional[str] = None) -> None:
        """
        Initialize the billiards environment.

        Args:
            render_mode: "human" for GUI visualization, None for headless.
        """
        super().__init__()

        self.render_mode = render_mode
        self.physics = BilliardsPhysics(render=(render_mode == "human"))

        # Action space: normalized impulse direction [-1, 1] for x and y
        # Will be scaled to [0, IMPULSE_SCALE] before applying to physics
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32
        )

        # Observation space: [cue_x, cue_y, cue_vx, cue_vy, obj_x, obj_y, obj_vx, obj_vy]
        # Using loose bounds since balls stay on table (~[-2.5, 2.5] meters)
        self.observation_space = spaces.Box(
            low=-10.0,
            high=10.0,
            shape=(8,),
            dtype=np.float32
        )

        # Impulse scaling factor: action [-1, 1] -> impulse [0, IMPULSE_SCALE]
        self.IMPULSE_SCALE = 20.0

    def _get_obs(self) -> np.ndarray:
        """
        Get current observation from physics state.

        Returns:
            8D numpy array: [cue_x, cue_y, cue_vx, cue_vy, obj_x, obj_y, obj_vx, obj_vy]
        """
        state = self.physics.get_state()

        cue_pos = state['cue_ball']['position']
        cue_vel = state['cue_ball']['velocity']
        obj_pos = state['object_ball']['position']
        obj_vel = state['object_ball']['velocity']

        # Flatten to 8D vector
        obs = np.array([
            cue_pos[0], cue_pos[1], cue_vel[0], cue_vel[1],
            obj_pos[0], obj_pos[1], obj_vel[0], obj_vel[1]
        ], dtype=np.float32)

        return obs

    def _get_info(self) -> Dict[str, Any]:
        """Return additional info dictionary."""
        state = self.physics.get_state()
        cue_pos = np.array(state['cue_ball']['position'][:2])
        obj_pos = np.array(state['object_ball']['position'][:2])
        distance = np.linalg.norm(cue_pos - obj_pos)

        return {
            'distance_between_balls': distance,
        }

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to initial state.

        Args:
            seed: Random seed for reproducibility.
            options: Optional dictionary with reset options.

        Returns:
            Tuple of (observation, info dict)
        """
        super().reset(seed=seed)

        self.physics.reset()

        observation = self._get_obs()
        info = self._get_info()

        return observation, info

    def step(
        self,
        action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one environment step.

        Args:
            action: 2D array [dx, dy] with values in [-1, 1]

        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Scale action from [-1, 1] to impulse magnitude [0, IMPULSE_SCALE]
        # Using absolute value and direction preservation
        scaled_action = action * self.IMPULSE_SCALE / 2.0

        # Apply impulse to cue ball
        self.physics.apply_impulse(scaled_action[0], scaled_action[1])

        # Run physics simulation until balls stop
        self.physics.step_until_stopped()

        # Get new observation
        observation = self._get_obs()

        # Calculate reward: negative distance between balls
        info = self._get_info()
        reward = -info['distance_between_balls']

        # Single shot: always terminates after one action
        terminated = False
        truncated = False

        return observation, reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        """
        Render the environment.

        Args:
            mode: Rendering mode (unused, PyBullet handles rendering)

        Returns:
            RGB array if render_mode is "rgb_array", None otherwise.
        """
        # Rendering is handled by PyBullet's built-in GUI
        # No custom rendering needed
        return None

    def close(self) -> None:
        """Clean up environment resources."""
        self.physics.close()
        super().close()


if __name__ == '__main__':
    import time

    print("Creating BilliardsEnv with render_mode='human'...")
    env = BilliardsEnv(render_mode="human")

    print("\nResetting environment...")
    obs, info = env.reset()
    print(f"Initial observation: {obs}")
    print(f"Info: {info}")

    # Wait 3 seconds before hitting - watch the GUI window
    print("\nWaiting 3 seconds before action (watch the balls in GUI)...")
    time.sleep(3)

    print("\nTaking random action...")
    action = env.action_space.sample()
    print(f"Action (normalized): {action}")

    print("\nExecuting step...")
    obs, reward, done, truncated, info = env.step(action)

    print("\n" + "=" * 50)
    print("STEP RESULT:")
    print(f"  Action taken: {action}")
    print(f"  Observation: {obs}")
    print(f"  Reward: {reward:.4f}")
    print(f"  Terminated: {done}")
    print(f"  Truncated: {truncated}")
    print(f"  Info: {info}")
    print("=" * 50)

    # Keep GUI open for 10 seconds after step to observe result
    print("\nKeeping GUI open for 10 seconds (observe the collision)...")
    time.sleep(10)

    print("\nClosing environment...")
    env.close()
