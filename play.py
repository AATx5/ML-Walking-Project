from envs.Basic_crab_V1 import SpiderEnv
import argparse, os, yaml
import imageio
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

obs, info = env.reset()
frames = []
steps = a.seconds * 100          # the env runs at 100 steps per second (dt = 0.01)
for step in range(steps):
    action, _states = model.predict(stats.normalize_obs(obs), deterministic=not a.sample)
    obs, reward, terminated, truncated, info = env.step(action)
    if a.video and step % 2 == 0:   # every second step = 50 frames per second
        frames.append(env.render())
    if terminated or truncated:
        obs, info = env.reset()
env.close()

if a.video:
    imageio.mimsave(a.video, frames, fps=50)
    print("saved", a.video)
