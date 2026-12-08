from envs.Basic_crab_V1 import SpiderEnv
import argparse, os, yaml
import imageio
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# Watch a trained run.
#   python play.py --run-name my_run                      opens the MuJoCo window
#   python play.py --run-name my_run --video clip.mp4     saves a video instead
#   python play.py --run-name my_run --model 1999968      uses a checkpoint instead of final.zip

p = argparse.ArgumentParser()
p.add_argument("--run-name", required=True)
p.add_argument("--model", default="final")      # "final" or the step number of a checkpoint, like 1999968
p.add_argument("--video", default=None)         # a file name like clip.mp4. Leave it out to open the window
p.add_argument("--seconds", type=int, default=20)
p.add_argument("--sample", action="store_true") # use the random actions the policy trained with (default: its best guess)
p.add_argument("--target", type=float, nargs=2, default=None, metavar=("VX", "VY"))  # m/s, e.g. --target 0 0.8 = left
a = p.parse_args()

run_dir = os.path.join("outputs", a.run_name)

# the config that train.py copied into the run folder, so the env has the same settings as when it trained
kwargs = None
for name in os.listdir(run_dir):
    if name.endswith(".yaml"):
        kwargs = yaml.safe_load(open(os.path.join(run_dir, name)))
if kwargs is None:
    raise SystemExit("no yaml config found in " + run_dir)

# get the camera closer to the robot than the default
kwargs["default_camera_config"] = {"trackbodyid": 1, "distance": 1.3, "elevation": -22, "azimuth": 135}

if a.model == "final":
    model_file = os.path.join(run_dir, "final.zip")
    stats_file = os.path.join(run_dir, "vecnormalize.pkl")
else:
    model_file = os.path.join(run_dir, "rl_model_" + a.model + "_steps.zip")
    stats_file = os.path.join(run_dir, "rl_model_vecnormalize_" + a.model + "_steps.pkl")

model = PPO.load(model_file, device="cpu")
# the model trained on normalized observations, so load the saved statistics to normalize them the same way
stats = VecNormalize.load(stats_file, DummyVecEnv([lambda: SpiderEnv(**kwargs)]))

if a.video:
    env = SpiderEnv(render_mode="rgb_array", width=720, height=480, **kwargs)
else:
    env = SpiderEnv(render_mode="human", **kwargs)

def start():
    obs, info = env.reset()
    if a.target is not None:
        env.target_velocity = np.array(a.target, dtype=float)
        obs = env._get_obs(env.get_foot_contacts())   # rebuild the observation so the policy sees the new command
    return obs

obs = start()
frames = []
steps = a.seconds * 100          # the env runs at 100 steps per second (dt = 0.01)
start_xy = None                  # where the robot is after a 3 s warm-up, for measuring its speed
for step in range(steps):
    action, _states = model.predict(stats.normalize_obs(obs), deterministic=not a.sample)
    obs, reward, terminated, truncated, info = env.step(action)
    if a.video and step % 2 == 0:   # every second step = 50 frames per second
        frames.append(env.render())
    if terminated or truncated:
        obs = start()
        start_xy = None             # the robot went back to the start, so the speed measurement is no longer valid
    if step == 300:
        start_xy = env.data.qpos[0:2].copy()

# speed = straight-line distance travelled since the warm-up / time
if start_xy is not None:
    seconds_measured = (steps - 300) * env.dt
    distance = np.linalg.norm(env.data.qpos[0:2] - start_xy)
    print(f"speed: {distance / seconds_measured:.2f} m/s over the last {seconds_measured:.0f} s")
else:
    print("speed: not measured (the robot fell after the warm-up, or --seconds was 3 or less)")
env.close()

if a.video:
    imageio.mimsave(a.video, frames, fps=50)
    print("saved", a.video)
