"""
BilliardsPhysics: Pure Physics Layer for AI-Billiards.

This module provides a standalone PyBullet-based physics simulation
without any Gymnasium dependencies. It serves as the decoupled
"Physics Layer" beneath the future Gym wrapper.
"""

from __future__ import annotations

import pybullet as p
import numpy as np
from typing import Dict, Tuple

# ============================================================================
# Physical Constants
# ============================================================================

TABLE_WIDTH = 2.5       # meters
TABLE_LENGTH = 3.5      # meters
TABLE_HEIGHT = 0.1      # meters (plane thickness)
CUSHION_HEIGHT = 0.15   # meters
CUSHION_THICKNESS = 0.08  # meters

BALL_RADIUS = 0.028     # meters (standard billiard ball radius)
BALL_MASS = 0.17        # kg (standard billiard ball mass)

# Initial ball positions (within table boundaries)
# Table X range: [-TABLE_WIDTH/2, TABLE_WIDTH/2] = [-1.25, 1.25]
# Cushions at: ±(TABLE_WIDTH/2 + CUSHION_THICKNESS/2) = ±1.29
CUE_BALL_START = (-0.8, 0.0, BALL_RADIUS)
OBJECT_BALL_START = (0.8, 0.0, BALL_RADIUS)

# Physics parameters
GRAVITY = (0, 0, -9.81)
RESTITUTION = 0.9       # bounciness
FRICTION = 0.05         # rolling friction (lower for billiard felt)
LINEAR_VELOCITY_THRESHOLD = 0.005  # stopping threshold


class BilliardsPhysics:
    """
    Standalone PyBullet physics simulation for billiards.

    This class manages the complete physics simulation including:
    - Table surface and cushions
    - Cue ball and object ball
    - Impulse-based shooting

    It has NO dependencies on Gymnasium, ensuring strict layer separation.
    """

    def __init__(self, render: bool = True) -> None:
        """
        Initialize the physics simulation.

        Args:
            render: If True, use PyBullet GUI; if False, use DIRECT mode.
        """
        # Connect to PyBullet
        if render:
            self.client_id = p.connect(p.GUI)
        else:
            self.client_id = p.connect(p.DIRECT)

        p.setGravity(*GRAVITY, physicsClientId=self.client_id)
        p.setPhysicsEngineParameter(
            enableConeFriction=1,
            physicsClientId=self.client_id
        )

        # Store body IDs
        self.plane_id: int = -1
        self.cushion_ids: list[int] = []
        self.cue_ball_id: int = -1
        self.object_ball_id: int = -1

        self._load_scene()

    def _load_scene(self) -> None:
        """Load the complete billiard scene: table, cushions, and balls."""
        # Create ground plane for collision (invisible, below table surface)
        ground_collision = p.createCollisionShape(
            p.GEOM_PLANE,
            physicsClientId=self.client_id
        )
        self.plane_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=ground_collision,
            basePosition=[0, 0, -0.05],
            physicsClientId=self.client_id
        )

        # Create table surface (visual only, green felt)
        table_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[TABLE_WIDTH / 2, TABLE_LENGTH / 2, TABLE_HEIGHT / 2],
            rgbaColor=[0.2, 0.5, 0.1, 1],  # Green felt
            physicsClientId=self.client_id
        )
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=ground_collision,
            baseVisualShapeIndex=table_visual,
            basePosition=[0, 0, -TABLE_HEIGHT / 2],
            physicsClientId=self.client_id
        )

        # Create four cushions (walls)
        cushion_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[CUSHION_THICKNESS / 2, TABLE_LENGTH / 2, CUSHION_HEIGHT / 2],
            rgbaColor=[0.4, 0.2, 0.1, 1],  # Brown wood
            physicsClientId=self.client_id
        )

        # Left cushion
        left_cushion_collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[CUSHION_THICKNESS / 2, TABLE_LENGTH / 2, CUSHION_HEIGHT / 2],
            physicsClientId=self.client_id
        )
        left_cushion = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=left_cushion_collision,
            baseVisualShapeIndex=cushion_visual,
            basePosition=[
                -TABLE_WIDTH / 2 - CUSHION_THICKNESS / 2,
                0,
                CUSHION_HEIGHT / 2
            ],
            physicsClientId=self.client_id
        )
        self.cushion_ids.append(left_cushion)

        # Right cushion
        right_cushion_collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[CUSHION_THICKNESS / 2, TABLE_LENGTH / 2, CUSHION_HEIGHT / 2],
            physicsClientId=self.client_id
        )
        right_cushion = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=right_cushion_collision,
            baseVisualShapeIndex=cushion_visual,
            basePosition=[
                TABLE_WIDTH / 2 + CUSHION_THICKNESS / 2,
                0,
                CUSHION_HEIGHT / 2
            ],
            physicsClientId=self.client_id
        )
        self.cushion_ids.append(right_cushion)

        # Create cushion visual for top and bottom (different orientation)
        cushion_visual_h = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[TABLE_WIDTH / 2, CUSHION_THICKNESS / 2, CUSHION_HEIGHT / 2],
            rgbaColor=[0.4, 0.2, 0.1, 1],
            physicsClientId=self.client_id
        )

        # Top cushion
        top_cushion_collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[TABLE_WIDTH / 2, CUSHION_THICKNESS / 2, CUSHION_HEIGHT / 2],
            physicsClientId=self.client_id
        )
        top_cushion = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=top_cushion_collision,
            baseVisualShapeIndex=cushion_visual_h,
            basePosition=[
                0,
                TABLE_LENGTH / 2 + CUSHION_THICKNESS / 2,
                CUSHION_HEIGHT / 2
            ],
            physicsClientId=self.client_id
        )
        self.cushion_ids.append(top_cushion)

        # Bottom cushion
        bottom_cushion_collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[TABLE_WIDTH / 2, CUSHION_THICKNESS / 2, CUSHION_HEIGHT / 2],
            physicsClientId=self.client_id
        )
        bottom_cushion = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=bottom_cushion_collision,
            baseVisualShapeIndex=cushion_visual_h,
            basePosition=[
                0,
                -TABLE_LENGTH / 2 - CUSHION_THICKNESS / 2,
                CUSHION_HEIGHT / 2
            ],
            physicsClientId=self.client_id
        )
        self.cushion_ids.append(bottom_cushion)

        # Create balls with separate collision shapes for proper detection
        cue_ball_collision = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=BALL_RADIUS,
            physicsClientId=self.client_id
        )
        object_ball_collision = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=BALL_RADIUS,
            physicsClientId=self.client_id
        )

        # Cue ball (white)
        cue_ball_visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=BALL_RADIUS,
            rgbaColor=[1, 1, 1, 1],  # White
            physicsClientId=self.client_id
        )
        self.cue_ball_id = p.createMultiBody(
            baseMass=BALL_MASS,
            baseCollisionShapeIndex=cue_ball_collision,
            baseVisualShapeIndex=cue_ball_visual,
            basePosition=CUE_BALL_START,
            baseOrientation=[0, 0, 0, 1],
            physicsClientId=self.client_id
        )
        p.changeDynamics(
            self.cue_ball_id,
            -1,
            restitution=RESTITUTION,
            lateralFriction=FRICTION,
            physicsClientId=self.client_id
        )

        # Object ball (red)
        object_ball_visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=BALL_RADIUS,
            rgbaColor=[0.8, 0.1, 0.1, 1],  # Red
            physicsClientId=self.client_id
        )
        self.object_ball_id = p.createMultiBody(
            baseMass=BALL_MASS,
            baseCollisionShapeIndex=object_ball_collision,
            baseVisualShapeIndex=object_ball_visual,
            basePosition=OBJECT_BALL_START,
            baseOrientation=[0, 0, 0, 1],
            physicsClientId=self.client_id
        )
        p.changeDynamics(
            self.object_ball_id,
            -1,
            restitution=RESTITUTION,
            lateralFriction=FRICTION,
            physicsClientId=self.client_id
        )

    def reset(self) -> None:
        """
        Reset the simulation to initial state.

        Places both balls at their starting positions with zero velocity.
        """
        # Reset cue ball
        p.resetBasePositionAndOrientation(
            self.cue_ball_id,
            CUE_BALL_START,
            [0, 0, 0, 1],
            physicsClientId=self.client_id
        )
        p.resetBaseVelocity(
            self.cue_ball_id,
            linearVelocity=[0, 0, 0],
            angularVelocity=[0, 0, 0],
            physicsClientId=self.client_id
        )

        # Reset object ball
        p.resetBasePositionAndOrientation(
            self.object_ball_id,
            OBJECT_BALL_START,
            [0, 0, 0, 1],
            physicsClientId=self.client_id
        )
        p.resetBaseVelocity(
            self.object_ball_id,
            linearVelocity=[0, 0, 0],
            angularVelocity=[0, 0, 0],
            physicsClientId=self.client_id
        )

    def apply_impulse(self, impulse_x: float, impulse_y: float) -> None:
        """
        Apply a central impulse to the Cue Ball.

        Args:
            impulse_x: Impulse in X direction (N*s)
            impulse_y: Impulse in Y direction (N*s)
        """
        # Apply impulse to cue ball with small upward component for realistic roll
        impulse_position = [0, 0, 0]  # Center of mass
        impulse = [impulse_x, impulse_y, 0.1]  # Small upward component

        p.applyExternalForce(
            objectUniqueId=self.cue_ball_id,
            linkIndex=-1,  # -1 for base (center of mass)
            forceObj=impulse,
            posObj=impulse_position,
            flags=p.LINK_FRAME,
            physicsClientId=self.client_id
        )

    def step_until_stopped(self, max_steps: int = 10000, sample_interval: int = 50) -> Tuple[Tuple[float, float], Tuple[float, float], list]:
        """
        Run physics simulation until both balls stop moving.

        The loop breaks when linear velocities of BOTH balls drop below
        the threshold, or max_steps is reached.

        Args:
            max_steps: Maximum number of simulation steps to prevent infinite loops.

        Returns:
            Tuple of (cue_ball_position, object_ball_position) as (x, y) coordinates.
        """
        steps = 0
        history = []
        physics_time = 0.0
        timestep = 1.0 / 240.0  # PyBullet default timestep

        while steps < max_steps:
            p.stepSimulation(physicsClientId=self.client_id)
            steps += 1
            physics_time += timestep

            # Sample positions at intervals
            if steps % sample_interval == 0:
                try:
                    cue_pos = p.getBasePositionAndOrientation(
                        self.cue_ball_id, physicsClientId=self.client_id
                    )[0]
                    object_pos = p.getBasePositionAndOrientation(
                        self.object_ball_id, physicsClientId=self.client_id
                    )[0]
                    history.append({
                        'step': steps,
                        'time': round(physics_time, 4),
                        'cue_x': round(cue_pos[0], 5),
                        'cue_y': round(cue_pos[1], 5),
                        'object_x': round(object_pos[0], 5),
                        'object_y': round(object_pos[1], 5),
                    })
                except p.error:
                    pass

            try:
                cue_vel = p.getBaseVelocity(
                    self.cue_ball_id,
                    physicsClientId=self.client_id
                )[0]
                object_vel = p.getBaseVelocity(
                    self.object_ball_id,
                    physicsClientId=self.client_id
                )[0]

                cue_speed = np.linalg.norm(cue_vel)
                object_speed = np.linalg.norm(object_vel)

                if cue_speed < LINEAR_VELOCITY_THRESHOLD and object_speed < LINEAR_VELOCITY_THRESHOLD:
                    break
            except p.error:
                break

        # Return final positions (x, y)
        try:
            cue_pos_final = p.getBasePositionAndOrientation(
                self.cue_ball_id, physicsClientId=self.client_id
            )[0]
            object_pos_final = p.getBasePositionAndOrientation(
                self.object_ball_id, physicsClientId=self.client_id
            )[0]
        except p.error:
            cue_pos_final = (0.0, 0.0, 0.0)
            object_pos_final = (0.0, 0.0, 0.0)

        return (cue_pos_final[0], cue_pos_final[1]), (object_pos_final[0], object_pos_final[1]), history

    def get_state(self) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Get the current state of all balls.

        Returns:
            Dictionary containing positions and velocities of both balls.
            Format:
            {
                'cue_ball': {
                    'position': np.array([x, y, z]),
                    'velocity': np.array([vx, vy, vz]),
                    'orientation': np.array([x, y, z, w]),
                    'angular_velocity': np.array([wx, wy, wz])
                },
                'object_ball': { ... }
            }
        """
        cue_pos, cue_orient = p.getBasePositionAndOrientation(
            self.cue_ball_id, physicsClientId=self.client_id
        )
        cue_lin_vel, cue_ang_vel = p.getBaseVelocity(
            self.cue_ball_id, physicsClientId=self.client_id
        )

        object_pos, object_orient = p.getBasePositionAndOrientation(
            self.object_ball_id, physicsClientId=self.client_id
        )
        object_lin_vel, object_ang_vel = p.getBaseVelocity(
            self.object_ball_id, physicsClientId=self.client_id
        )

        return {
            'cue_ball': {
                'position': np.array(cue_pos),
                'velocity': np.array(cue_lin_vel),
                'orientation': np.array(cue_orient),
                'angular_velocity': np.array(cue_ang_vel),
            },
            'object_ball': {
                'position': np.array(object_pos),
                'velocity': np.array(object_lin_vel),
                'orientation': np.array(object_orient),
                'angular_velocity': np.array(object_ang_vel),
            }
        }

    def close(self) -> None:
        """Disconnect from PyBullet."""
        p.disconnect(physicsClientId=self.client_id)

    def __del__(self) -> None:
        """Cleanup on deletion."""
        try:
            p.disconnect(physicsClientId=self.client_id)
        except Exception:
            pass


if __name__ == '__main__':
    import time

    print("Initializing BilliardsPhysics with render=True...")
    physics = BilliardsPhysics(render=True)

    print("Resetting simulation...")
    physics.reset()

    # Small delay to let GUI initialize
    time.sleep(0.5)

    # Calculate direction to object ball and apply impulse
    cue_xy = CUE_BALL_START[:2]
    object_xy = OBJECT_BALL_START[:2]
    direction = np.array(object_xy) - np.array(cue_xy)
    distance = np.linalg.norm(direction)
    impulse = direction / distance * 8.0  # 8 N*s magnitude

    # Strong impulse for visible collision
    impulse = direction / distance * 8.0  # 8 N*s

    print(f"Applying impulse: ({impulse[0]:.3f}, {impulse[1]:.3f})")
    physics.apply_impulse(impulse[0], impulse[1])

    print("Running simulation...")
    cue_final, object_final, history = physics.step_until_stopped(sample_interval=50)

    # Print time-series data
    print("\n" + "=" * 70)
    print("TIME-SERIES POSITION DATA")
    print("=" * 70)
    print(f"{'Step':>6} {'Time(s)':>8} {'Cue_X':>10} {'Cue_Y':>10} {'Obj_X':>10} {'Obj_Y':>10}")
    print("-" * 70)
    for h in history:
        print(f"{h['step']:>6} {h['time']:>8.4f} {h['cue_x']:>10.5f} {h['cue_y']:>10.5f} {h['object_x']:>10.5f} {h['object_y']:>10.5f}")
    print("=" * 70)

    print("\n" + "=" * 50)
    print("FINAL STATE:")
    print(f"  Cue Ball position (x, y): ({cue_final[0]:.4f}, {cue_final[1]:.4f})")
    print(f"  Object Ball position (x, y): ({object_final[0]:.4f}, {object_final[1]:.4f})")

    state = physics.get_state()
    print("\nFull State:")
    print(f"  Cue Ball velocity: {state['cue_ball']['velocity']}")
    print(f"  Object Ball velocity: {state['object_ball']['velocity']}")
    print("=" * 50)

    # Keep window open for user to observe
    print("\nSimulation complete. Keeping window open for 10 seconds...")
    time.sleep(10)

    print("Closing physics simulation...")
    physics.close()
