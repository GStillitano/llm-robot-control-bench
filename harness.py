"""Robot Harness bridging high-level LLM tool calls to robosuite's 20 Hz physics loop.

Supports three control abstraction levels:
  - direct:  move_ee(dx, dy, dz) + set_gripper(state)
  - keypose: move_to_pose(x, y, z) + set_gripper(state)
  - skills:  pick(x, y, z), place(x, y, z)
"""

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import robosuite as suite
from robosuite.utils.placement_samplers import UniformRandomSampler


# Safe workspace bounds for absolute keypose control (meters, Panda table frame).
WORKSPACE_LOW = np.array([-0.35, -0.35, 0.80], dtype=np.float64)
WORKSPACE_HIGH = np.array([0.35, 0.35, 1.25], dtype=np.float64)


class RobotHarness:
    def __init__(
        self,
        env_name: str = "Lift",
        horizon: int = 600,
        render_obs: bool = True,
        record_video: bool = False,
        x_range: list[float] | None = None,
        y_range: list[float] | None = None,
    ) -> None:
        self.env_name = env_name
        self.render_obs = render_obs
        self.record_video = record_video

        placement_initializer = None
        if x_range is not None and y_range is not None:
            placement_initializer = UniformRandomSampler(
                name="ObjectSampler",
                x_range=x_range,
                y_range=y_range,
                rotation=None,
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=(0, 0, 0.8),
                z_offset=0.01,
            )

        self.env = suite.make(
            env_name=env_name,
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            control_freq=20,
            horizon=horizon,
            placement_initializer=placement_initializer,
        )
        self.renderer = (
            mujoco.Renderer(self.env.sim.model._model, height=256, width=256)
            if (render_obs or record_video)
            else None
        )
        self.frames: list[np.ndarray] = []
        self.gripper_state: float = -1.0  # -1.0 = open, +1.0 = closed
        self.sim_steps: int = 0
        self.done: bool = False
        self._last_obs: dict = {}

    def _render_frame(self) -> np.ndarray:
        """Render front (agentview) + wrist (eye-in-hand) cameras side-by-side."""
        assert self.renderer is not None, "Renderer disabled (set render_obs=True or record_video=True)."
        data = self.env.sim.data._data
        self.renderer.update_scene(data, camera="agentview")
        front = self.renderer.render().copy()
        self.renderer.update_scene(data, camera="robot0_eye_in_hand")
        wrist = self.renderer.render().copy()
        return np.concatenate([front, wrist], axis=1)

    def _step_env(self, action: np.ndarray) -> None:
        """Step physics once, increment sim step counter, and optionally record a video frame."""
        if self.done:
            return
        self._last_obs, _, self.done, _ = self.env.step(action)
        self.sim_steps += 1
        if self.record_video:
            self.frames.append(self._render_frame())

    def reset(self, seed: int | None = None) -> dict:
        """Reset the simulation with an optional seed and return the initial observation."""
        if seed is not None:
            np.random.seed(seed)
            rng = np.random.default_rng(seed)
            self.env.rng = rng
            if getattr(self.env, "placement_initializer", None) is not None:
                self.env.placement_initializer.rng = rng
            for robot in getattr(self.env, "robots", []):
                if hasattr(robot, "rng"):
                    robot.rng = rng
        self._last_obs = self.env.reset()
        self.gripper_state = -1.0
        self.sim_steps = 0
        self.done = False
        self.frames = [self._render_frame()] if self.record_video else []
        return self.get_observation()

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------
    def get_text_state(self) -> dict:
        """Return structured text-friendly state (no images) for the current task."""
        if self.env_name == "Lift" :
            objects: dict = {"red_cube": np.round(self._last_obs["cube_pos"], 3).tolist()}
        elif self.env_name == "Stack" : 
            objects: dict = {
                "red_cube_A" : np.round(self._last_obs["cubeA_pos"], 3).tolist(),
                "green_cube_B" : np.round(self._last_obs["cubeB_pos"], 3).tolist()
            }
        elif self.env_name == "PickPlaceCan" : 
            objects: dict = {"can" : np.round(self._last_obs["Can_pos"], 3).tolist()}
        else:
            objects = {}

        state: dict = {
            "eef_pos" : np.round(self._last_obs['robot0_eef_pos'],3).tolist(),
            "gripper" : "open" if self.gripper_state < 0 else "closed",
            "success" : bool(self.env._check_success()),
            "objects" : objects
        }

        return state


    def get_observation(self) -> dict:
        """Return current observation dict (proprioception, optional text objects, optional RGB)."""
        eef_pos = np.round(self._last_obs["robot0_eef_pos"], 3).tolist()
        gripper = "open" if self.gripper_state < 0 else "closed"
        success = bool(self.env._check_success())

        obs: dict = {
            "eef_pos": eef_pos,
            "gripper": gripper,
            "success": success,
        }
        if self.render_obs:
            obs["image"] = self._render_frame()
        return obs

    # ------------------------------------------------------------------
    # Control Mode 1: Direct relative control
    # ------------------------------------------------------------------
    def move_ee(self, dx: float, dy: float, dz: float, max_steps: int = 45) -> dict:
        """Move end-effector by a clamped relative delta (dx, dy, dz) in meters."""
        dx, dy, dz = np.clip([dx, dy, dz], -0.15, 0.15)
        target = np.array(self._last_obs["robot0_eef_pos"]) + np.array([dx, dy, dz])
        for _ in range(max_steps):
            error = target - self._last_obs["robot0_eef_pos"]
            if np.linalg.norm(error) < 0.005:
                break
            action = np.zeros(7, dtype=np.float32)
            action[:3] = np.clip(error * 5.0, -1.0, 1.0)
            action[6] = self.gripper_state
            self._step_env(action)
        return self.get_observation()

    def set_gripper(self, state: str, steps: int = 15) -> dict:
        """Open or close the parallel gripper ('open' or 'close')."""
        self.gripper_state = -1.0 if state == "open" else 1.0
        action = np.zeros(7, dtype=np.float32)
        action[6] = self.gripper_state
        for _ in range(steps):
            self._step_env(action)
        return self.get_observation()

    # ------------------------------------------------------------------
    # Control Mode 2: Sparse absolute keypose control
    # ------------------------------------------------------------------
    def move_to_pose(self, x: float, y: float, z: float, max_steps: int = 80) -> dict:
        """Move end-effector to an absolute 3D target pose (x, y, z) in world coordinates."""

        action = np.zeros(7, dtype=np.float32)
        target = np.clip([x,y,z], WORKSPACE_LOW, WORKSPACE_HIGH)
        for _ in range(max_steps) : 
            error = target - self._last_obs["robot0_eef_pos"]
            if np.linalg.norm(error) < 0.005 :
                break
            action[:3] = np.clip(error * 5, -1.0, 1.0)
            action[6] = self.gripper_state
            self._step_env(action)
        return self.get_observation()
            
        

    # ------------------------------------------------------------------
    # Control Mode 3: High-level manipulation skills
    # ------------------------------------------------------------------
    def pick(self, x: float, y: float, z: float, hover_offset: float = 0.12) -> dict:
        """High-level pick skill at object position (x, y, z)."""
        self.set_gripper("open")
        self.move_to_pose(x,y,z + hover_offset)
        self.move_to_pose(x,y,z + 0.005)
        self.set_gripper("close")
        self.move_to_pose(x,y,z + hover_offset + 0.08)
        return self.get_observation()
        

    def place(self, x: float, y: float, z: float, hover_offset: float = 0.12, release_offset: float = 0.045) -> dict:
        """High-level place skill at target position (x, y, z)."""
        self.move_to_pose(x,y,z + hover_offset)
        self.move_to_pose(x,y,z + release_offset)
        self.set_gripper("open")
        self.move_to_pose(x,y,z + hover_offset)
        return self.get_observation()
        

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    def save_video(self, path: str | Path) -> None:
        if not self.frames:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(path, self.frames, fps=20)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
        self.env.close()
