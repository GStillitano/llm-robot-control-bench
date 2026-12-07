"""Headless robosuite Lift demo.

Runs a simple scripted pick-and-lift controller on a Franka Panda arm,
saves a side-by-side (front + wrist camera) MP4 video and a PNG snapshot
of what the robot-use agent sees.
"""

from pathlib import Path
import imageio.v2 as imageio
import mujoco
import numpy as np
import robosuite as suite


OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def render_side_by_side(renderer: mujoco.Renderer, data: mujoco.MjData) -> np.ndarray:
    """Render upright side-by-side RGB frames of front + wrist cameras."""
    renderer.update_scene(data, camera="agentview")
    front = renderer.render().copy()
    renderer.update_scene(data, camera="robot0_eye_in_hand")
    wrist = renderer.render().copy()
    return np.concatenate([front, wrist], axis=1)


def scripted_policy(obs: dict, step: int) -> np.ndarray:
    """Simple 3-phase proportional controller: hover -> descend & grasp -> lift."""
    eef_pos = obs["robot0_eef_pos"]
    cube_pos = obs["cube_pos"]

    if step < 45:
        # Phase 1: move above the cube with gripper open
        target = cube_pos + np.array([0.0, 0.0, 0.12])
        gripper = -1.0
    elif step < 80:
        # Phase 2: descend onto the cube with gripper open
        target = cube_pos + np.array([0.0, 0.0, 0.005])
        gripper = -1.0
    elif step < 100:
        # Phase 3: close gripper on the cube
        target = cube_pos + np.array([0.0, 0.0, 0.005])
        gripper = 1.0
    else:
        # Phase 4: lift straight up
        target = cube_pos + np.array([0.0, 0.0, 0.25])
        gripper = 1.0

    delta_pos = np.clip((target - eef_pos) * 5.0, -1.0, 1.0)
    action = np.zeros(7, dtype=np.float32)
    action[:3] = delta_pos
    action[6] = gripper
    return action


def main() -> None:
    env = suite.make(
        env_name="Lift",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=20,
        horizon=160,
    )

    obs = env.reset()
    renderer = mujoco.Renderer(env.sim.model._model, height=256, width=256)
    frames = [render_side_by_side(renderer, env.sim.data._data)]

    # Save initial observation snapshot
    imageio.imwrite(OUTPUT_DIR / "snapshot_start.png", frames[0])

    success = False
    for step in range(150):
        action = scripted_policy(obs, step)
        obs, reward, done, info = env.step(action)
        frames.append(render_side_by_side(renderer, env.sim.data._data))
        if env._check_success():
            success = True

    imageio.imwrite(OUTPUT_DIR / "snapshot_end.png", frames[-1])

    video_path = OUTPUT_DIR / "lift_demo.mp4"
    imageio.mimsave(video_path, frames, fps=20)

    renderer.close()
    env.close()
    print(f"Task success: {success}")
    print(f"Saved video:     {video_path}")
    print(f"Saved snapshots: {OUTPUT_DIR / 'snapshot_start.png'}, {OUTPUT_DIR / 'snapshot_end.png'}")


if __name__ == "__main__":
    main()
