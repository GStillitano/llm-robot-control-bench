"""Live interactive 3D MuJoCo viewer demo on macOS.

Run with mjpython (bundled with mujoco) so macOS opens the GUI on the main thread:
    .venv/bin/mjpython demo_live.py
"""

import time
import numpy as np
import robosuite as suite


def scripted_policy(obs: dict, step: int) -> np.ndarray:
    eef_pos = obs["robot0_eef_pos"]
    cube_pos = obs["cube_pos"]

    if step < 45:
        target = cube_pos + np.array([0.0, 0.0, 0.12])
        gripper = -1.0
    elif step < 80:
        target = cube_pos + np.array([0.0, 0.0, 0.005])
        gripper = -1.0
    elif step < 100:
        target = cube_pos + np.array([0.0, 0.0, 0.005])
        gripper = 1.0
    else:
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
        has_renderer=True,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=20,
        horizon=200,
    )

    obs = env.reset()
    env.render()

    for step in range(180):
        action = scripted_policy(obs, step)
        obs, reward, done, info = env.step(action)
        env.render()
        time.sleep(0.03)

    print(f"Task success: {env._check_success()}")
    env.close()


if __name__ == "__main__":
    main()
