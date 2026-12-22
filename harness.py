"""Robot Harness bridging high-level LLM tool calls to robosuite's 20 Hz physics loop.

Supports three control abstraction levels (with optional 4-DOF wrist yaw):
  - direct:  move_ee(dx, dy, dz) + set_gripper(state)
  - keypose: move_to_pose(x, y, z, yaw=None) + set_gripper(state)
  - skills:  pick(x, y, z, yaw=None), place(x, y, z, yaw=None)

And calibrated MuJoCo RGB-D + segmentation perception (`get_object_position`) for `vision_tools` mode.
"""

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import robosuite as suite
from robosuite.utils.placement_samplers import UniformRandomSampler
from robosuite.utils.transform_utils import mat2euler, quat2mat


# Safe workspace bounds for absolute keypose control (meters, Panda table frame).
WORKSPACE_LOW = np.array([-0.35, -0.45, 0.80], dtype=np.float64)
WORKSPACE_HIGH = np.array([0.40, 0.50, 1.30], dtype=np.float64)


def _wrap_half_pi(angle: float) -> float:
    """Wrap yaw error to [-pi/2, pi/2] exploiting 180-degree parallel-gripper symmetry."""
    return float((angle + 0.5 * np.pi) % np.pi - 0.5 * np.pi)


class RobotHarness:
    def __init__(
        self,
        env_name: str = "Lift",
        horizon: int = 1500,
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

        make_kwargs: dict = dict(
            env_name=env_name,
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            control_freq=20,
            horizon=horizon,
        )
        if placement_initializer is not None:
            make_kwargs["placement_initializer"] = placement_initializer
        self.env = suite.make(**make_kwargs)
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

    def _get_eef_yaw(self) -> float:
        """Current end-effector yaw angle in radians around world +z."""
        return float(mat2euler(quat2mat(self._last_obs["robot0_eef_quat"]))[2])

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

        # Let dropped objects settle onto the table/bin for environments that spawn objects mid-air.
        if self.env_name in ("NutAssemblyRound", "PickPlaceCan"):
            settle_act = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
            for _ in range(15):
                self._last_obs, _, self.done, _ = self.env.step(settle_act)

        self.frames = [self._render_frame()] if self.record_video else []
        return self.get_observation()

    # ------------------------------------------------------------------
    # Observations & Calibrated RGB-D Perception Tool
    # ------------------------------------------------------------------
    def _site_pos(self, site_name: str) -> list[float]:
        sid = self.env.sim.model.site_name2id(site_name)
        return np.round(self.env.sim.data.site_xpos[sid], 3).tolist()

    def _body_pos(self, body_name: str) -> list[float]:
        bid = self.env.sim.model.body_name2id(body_name)
        return np.round(self.env.sim.data.body_xpos[bid], 3).tolist()

    def get_text_state(self) -> dict:
        """Return structured text-friendly state (no images) for the current task."""
        if self.env_name == "Lift":
            objects: dict = {"red_cube": np.round(self._last_obs["cube_pos"], 3).tolist()}
        elif self.env_name == "Stack":
            objects = {
                "red_cube_A": np.round(self._last_obs["cubeA_pos"], 3).tolist(),
                "green_cube_B": np.round(self._last_obs["cubeB_pos"], 3).tolist(),
            }
        elif self.env_name == "PickPlaceCan":
            objects = {
                "can": np.round(self._last_obs["Can_pos"], 3).tolist(),
                "target_bin": np.round(self.env.target_bin_placements[3], 3).tolist(),
            }
        elif self.env_name == "NutAssemblyRound":
            objects = {
                "round_nut_center": self._site_pos("RoundNut_default_site"),
                "round_nut_handle": self._site_pos("RoundNut_handle_site"),
                "round_peg": self._body_pos("peg2"),
            }
        else:
            objects = {}

        return {
            "eef_pos": np.round(self._last_obs["robot0_eef_pos"], 3).tolist(),
            "eef_yaw": round(self._get_eef_yaw(), 3),
            "gripper": "open" if self.gripper_state < 0 else "closed",
            "success": bool(self.env._check_success()),
            "objects": objects,
        }

    def get_observation(self) -> dict:
        """Return current observation dict (proprioception + optional RGB)."""
        eef_pos = np.round(self._last_obs["robot0_eef_pos"], 3).tolist()
        gripper = "open" if self.gripper_state < 0 else "closed"
        success = bool(self.env._check_success())

        obs: dict = {
            "eef_pos": eef_pos,
            "eef_yaw": round(self._get_eef_yaw(), 3),
            "gripper": gripper,
            "success": success,
        }
        if self.render_obs:
            obs["image"] = self._render_frame()
        return obs

    def _canonicalize_target_name(self, query: str) -> str:
        """Map natural-language or alias object queries to canonical task target names."""
        q = query.strip().lower().replace("-", "_").replace(" ", "_")
        alias_map = {
            "cube": "red_cube" if self.env_name == "Lift" else "red_cube_A",
            "red_cube": "red_cube" if self.env_name == "Lift" else "red_cube_A",
            "red": "red_cube" if self.env_name == "Lift" else "red_cube_A",
            "cubea": "red_cube_A",
            "cube_a": "red_cube_A",
            "red_cube_a": "red_cube_A",
            "green_cube": "green_cube_B",
            "green": "green_cube_B",
            "cubeb": "green_cube_B",
            "cube_b": "green_cube_B",
            "green_cube_b": "green_cube_B",
            "red_can": "can",
            "soda_can": "can",
            "can": "can",
            "bin": "target_bin",
            "target_bin": "target_bin",
            "can_bin": "target_bin",
            "target": "target_bin" if self.env_name == "PickPlaceCan" else "round_peg",
            "nut": "round_nut_center",
            "round_nut": "round_nut_center",
            "round_nut_center": "round_nut_center",
            "nut_center": "round_nut_center",
            "handle": "round_nut_handle",
            "nut_handle": "round_nut_handle",
            "round_nut_handle": "round_nut_handle",
            "peg": "round_peg",
            "round_peg": "round_peg",
            "peg2": "round_peg",
        }
        return alias_map.get(q, q)

    def _resolve_target_geom_ids(self, canonical_name: str) -> list[int]:
        """Return MuJoCo geom IDs corresponding to a canonical perception target."""
        m = self.env.sim.model._model

        def geoms_by_body(body_name: str) -> list[int]:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if bid < 0:
                return []
            return [i for i in range(m.ngeom) if int(m.geom_bodyid[i]) == int(bid)]

        def geoms_by_names(names: list[str]) -> list[int]:
            ids = []
            for n in names:
                gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
                if gid >= 0:
                    ids.append(int(gid))
            return ids

        if canonical_name == "red_cube":
            return geoms_by_body("cube_main")
        if canonical_name == "red_cube_A":
            return geoms_by_body("cubeA_main")
        if canonical_name == "green_cube_B":
            return geoms_by_body("cubeB_main")
        if canonical_name == "can":
            return geoms_by_body("Can_main")
        if canonical_name == "target_bin":
            return geoms_by_names(["VisualCan_g0"])
        if canonical_name == "round_nut_handle":
            return geoms_by_names(["RoundNut_g8_visual", "RoundNut_g8"])
        if canonical_name == "round_nut_center":
            ring_names = [f"RoundNut_g{i}_visual" for i in range(8)] + [f"RoundNut_g{i}" for i in range(8)]
            return geoms_by_names(ring_names)
        if canonical_name == "round_peg":
            return geoms_by_body("peg2")
        return []

    def _project_masked_depth_to_world(
        self,
        seg: np.ndarray,
        depth: np.ndarray,
        target_geom_ids: list[int],
        camera: str,
    ) -> tuple[np.ndarray | None, int]:
        """Back-project masked depth pixels into world coordinates using MuJoCo camera calibration."""
        if not target_geom_ids:
            return None, 0
        geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
        mask = (seg[:, :, 1] == geom_type) & np.isin(seg[:, :, 0], target_geom_ids)
        mask &= np.isfinite(depth) & (depth > 0.05) & (depth < 5.0)
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return None, 0

        m = self.env.sim.model._model
        d = self.env.sim.data._data
        cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        h, w = depth.shape
        fovy_rad = np.deg2rad(float(m.cam_fovy[cam_id]))
        f = 0.5 * h / np.tan(0.5 * fovy_rad)
        cx, cy = 0.5 * w, 0.5 * h

        zs = depth[ys, xs].astype(np.float64)
        # OpenGL camera frame: +X right, +Y up, -Z forward along optical axis.
        x_cam = (xs.astype(np.float64) + 0.5 - cx) * zs / f
        y_cam = -(ys.astype(np.float64) + 0.5 - cy) * zs / f
        z_cam = -zs
        pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)

        cam_pos = d.cam_xpos[cam_id]
        cam_mat = d.cam_xmat[cam_id].reshape(3, 3)
        pts_world = pts_cam @ cam_mat.T + cam_pos
        # Robust 3D bounding-box midpoint (p05..p95) avoids single-view front/top surface bias.
        if len(pts_world) >= 10:
            p_low = np.percentile(pts_world, 5, axis=0)
            p_high = np.percentile(pts_world, 95, axis=0)
            center = 0.5 * (p_low + p_high)
        else:
            center = np.median(pts_world, axis=0)
        return center, int(len(xs))

    def get_object_position(self, object_name: str, camera: str = "agentview") -> dict:
        """Estimate an object's 3D world position via calibrated RGB-D + segmentation back-projection."""
        assert self.renderer is not None, "Renderer disabled (set render_obs=True for vision_tools)."
        canonical = self._canonicalize_target_name(object_name)
        geom_ids = self._resolve_target_geom_ids(canonical)
        if not geom_ids:
            return {
                "found": False,
                "object_name": object_name,
                "error": f"Unknown target '{object_name}' for task {self.env_name}.",
            }

        data = self.env.sim.data._data
        cameras_to_try = [camera] + [c for c in ("agentview", "robot0_eye_in_hand") if c != camera]
        for cam in cameras_to_try:
            self.renderer.update_scene(data, camera=cam)
            try:
                self.renderer.enable_segmentation_rendering()
                seg = self.renderer.render().copy()
            finally:
                self.renderer.disable_segmentation_rendering()
            try:
                self.renderer.enable_depth_rendering()
                depth = self.renderer.render().copy()
            finally:
                self.renderer.disable_depth_rendering()

            pos, n_pix = self._project_masked_depth_to_world(seg, depth, geom_ids, cam)
            if pos is not None:
                return {
                    "found": True,
                    "object_name": canonical,
                    "position": np.round(pos, 3).tolist(),
                    "camera": cam,
                    "num_pixels": n_pix,
                    "method": "rgbd_segmentation_backprojection",
                }

        return {
            "found": False,
            "object_name": canonical,
            "error": "Target is not visible in front or wrist cameras (occluded or out of view).",
        }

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
    # Control Mode 2: Sparse absolute keypose control (3-DOF or 4-DOF with yaw)
    # ------------------------------------------------------------------
    def move_to_pose(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float | None = None,
        max_steps: int = 100,
    ) -> dict:
        """Move end-effector to an absolute 3D target pose (x, y, z) with optional wrist yaw (rad)."""
        target = np.clip([x, y, z], WORKSPACE_LOW, WORKSPACE_HIGH)
        for _ in range(max_steps):
            error = target - self._last_obs["robot0_eef_pos"]
            yaw_err = _wrap_half_pi(yaw - self._get_eef_yaw()) if yaw is not None else 0.0
            if np.linalg.norm(error) < 0.005 and abs(yaw_err) < 0.05:
                break
            action = np.zeros(7, dtype=np.float32)
            action[:3] = np.clip(error * 5.0, -1.0, 1.0)
            if yaw is not None:
                action[5] = np.clip(yaw_err * 2.0, -1.0, 1.0)
            action[6] = self.gripper_state
            self._step_env(action)
        return self.get_observation()

    # ------------------------------------------------------------------
    # Control Mode 3: High-level manipulation skills (3-DOF or 4-DOF with yaw)
    # ------------------------------------------------------------------
    def pick(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float | None = None,
        hover_offset: float | None = None,
    ) -> dict:
        """High-level pick skill at object position (x, y, z) with optional wrist yaw (rad)."""
        if hover_offset is None:
            hover_offset = 0.22 if self.env_name == "PickPlaceCan" else (0.14 if self.env_name == "NutAssemblyRound" else 0.12)
        grasp_dz = -0.003 if self.env_name == "NutAssemblyRound" else 0.005
        lift_extra = 0.06 if self.env_name == "PickPlaceCan" else 0.08
        grip_steps = 20 if self.env_name in ("PickPlaceCan", "NutAssemblyRound") else 15

        self.set_gripper("open")
        self.move_to_pose(x, y, z + hover_offset, yaw=yaw)
        self.move_to_pose(x, y, z + grasp_dz, yaw=yaw)
        self.set_gripper("close", steps=grip_steps)
        self.move_to_pose(x, y, z + hover_offset + lift_extra, yaw=yaw)
        return self.get_observation()

    def place(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float | None = None,
        hover_offset: float | None = None,
        release_offset: float | None = None,
    ) -> dict:
        """High-level place skill at target position (x, y, z) with optional wrist yaw (rad)."""
        if hover_offset is None:
            hover_offset = 0.26 if self.env_name == "PickPlaceCan" else (0.22 if self.env_name == "NutAssemblyRound" else 0.12)
        if release_offset is None:
            release_offset = 0.12 if self.env_name == "PickPlaceCan" else (0.08 if self.env_name == "NutAssemblyRound" else 0.045)
        grip_steps = 20 if self.env_name == "NutAssemblyRound" else 15

        self.move_to_pose(x, y, z + hover_offset, yaw=yaw)
        self.move_to_pose(x, y, z + release_offset, yaw=yaw)
        self.set_gripper("open", steps=grip_steps)
        self.move_to_pose(x, y, z + hover_offset, yaw=yaw)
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
