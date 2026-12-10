from envs.Basic_crab_V1 import SpiderEnv
import os, yaml
import gradio as gr
import imageio
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# Gradio demo: pick a point with the sliders and the robot walks there.
#   python demo.py    then open the link it prints

run_dir = os.path.join("outputs", "final_model_v2")
kwargs = yaml.safe_load(open(os.path.join(run_dir, "6_leg_walk_3.yaml")))
model = PPO.load(os.path.join(run_dir, "final.zip"), device="cpu")
stats = VecNormalize.load(os.path.join(run_dir, "vecnormalize.pkl"), DummyVecEnv([lambda: SpiderEnv(**kwargs)]))
env = SpiderEnv(render_mode="rgb_array", width=640, height=352, camera_name="track", **kwargs)   # the camera in spider.xml that follows the robot


def walk_to(goal_x, goal_y, top_speed):
    goal = np.array([goal_x, goal_y])
    env.reset()
    frames = []
    positions = []
    restart = 0         # the step the speed ramp starts from
    zigzag_until = 0

    for step in range(3000):   # 30 seconds at most
        position = env.data.qpos[0:2].copy()
        positions.append(position)
        distance = np.linalg.norm(goal - position)
        if distance < 0.15:
            break
        direction = (goal - position) / distance

        # if it got less than 10 cm closer in the last second it is stuck, so zig-zag the
        # command 60 degrees left and right for half a second to get it moving again
        if step - restart > 100 and np.dot(position - positions[-101], direction) < 0.1:
            restart = step
            zigzag_until = step + 50
        if step < zigzag_until:
            angle = np.radians(60) if (step // 25) % 2 == 0 else np.radians(-60)
            direction = np.array([direction[0] * np.cos(angle) - direction[1] * np.sin(angle),
                                  direction[0] * np.sin(angle) + direction[1] * np.cos(angle)])

        # start at 0.5 m/s and speed up by 0.75 m/s every second (full speed right away froze it in
        # some directions), slow down near the goal, and never go under 0.2 m/s (the slowest it trained on)
        ramp = 0.5 + 0.75 * (step - restart) * env.dt
        speed = np.clip(distance, 0.2, min(top_speed, ramp))

        env.target_velocity = direction * speed
        obs = env._get_obs(env.get_foot_contacts())   # rebuild the observation so the policy sees the new command
        action, _states = model.predict(stats.normalize_obs(obs), deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if step % 4 == 0:   # 25 frames per second
            frames.append(env.render())
        if terminated:
            break

    imageio.mimsave("demo.mp4", frames, fps=25)
    return "demo.mp4", f"stopped {distance:.2f} m from the goal after {step * env.dt:.1f} seconds"


gr.Interface(
    fn=walk_to,
    inputs=[gr.Slider(-5, 5, value=2, label="x (m)"),
            gr.Slider(-5, 5, value=1, label="y (m)"),
            gr.Slider(0.2, 2.0, value=1.0, label="top speed (m/s)")],
    outputs=[gr.Video(), gr.Textbox(label="result")],
    title="Spider robot demo",
    description="The robot starts at (0, 0). Pick a point and it walks there.",
    flagging_mode="never",
).launch()
