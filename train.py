from envs.Basic_crab_V1 import SpiderEnv
import argparse, os, shutil, yaml
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback

def main():

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/6_leg_walk.yaml")
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--steps", type=int, default=5_000_000)
    p.add_argument("--run-name", required=True)
    # to continue an earlier run give its model path without .zip, like: --resume outputs/old_run/final
    # (it needs the vecnormalize.pkl that sits in the same folder). Use a NEW --run-name so the old run is not overwritten
    p.add_argument("--resume", default=None)
    # starting exploration noise of a NEW model: std = exp(log_std_init). SB3's default 0.0 (std 1.0) made the
    # legs flail so hard that training episodes ended after ~0.5 s. -1.0 gives std 0.37. Ignored with --resume.
    p.add_argument("--log-std-init", type=float, default=-1.0)
    a = p.parse_args()

    run_dir = os.path.join("outputs", a.run_name)
    os.makedirs(run_dir, exist_ok=True)
    shutil.copy(a.config, run_dir)          # keeps config with the results

    kwargs = yaml.safe_load(open(a.config))

    def make_env():
        return gym.wrappers.TimeLimit(SpiderEnv(**kwargs), max_episode_steps=2000)

    env = make_vec_env(make_env, n_envs=a.n_envs, vec_env_cls=SubprocVecEnv)
    if a.resume:
        # work out which model file and which stats file to load. All of these work:
        #   --resume outputs/my_run                         (the run folder, uses final.zip)
        #   --resume my_run                                 (same thing, outputs/ is added for you)
        #   --resume outputs/my_run/final                   (.zip can be typed or left off)
        #   --resume outputs/my_run/rl_model_1999968_steps  (a checkpoint)
        path = a.resume
        if path.endswith(".zip"):
            path = path[:-4]
        if not os.path.exists(path + ".zip") and not os.path.isdir(path):
            path = os.path.join("outputs", path)       # the outputs/ part can be left off
        if os.path.isdir(path):
            path = os.path.join(path, "final")
        folder = os.path.dirname(path)
        name = os.path.basename(path)
        if name == "final":
            stats_file = os.path.join(folder, "vecnormalize.pkl")
        else:
            # a checkpoint like rl_model_1999968_steps has its stats in rl_model_vecnormalize_1999968_steps.pkl
            stats_file = os.path.join(folder, name.replace("rl_model_", "rl_model_vecnormalize_") + ".pkl")
        for f in (path + ".zip", stats_file):
            if not os.path.exists(f):
                raise SystemExit("resume failed: you gave '" + a.resume + "' but " + f + " does not exist")

        # load the saved normalization stats and the saved model, then keep training them
        env = VecNormalize.load(stats_file, env)
        env.training = True
        env.norm_reward = True
        model = PPO.load(path + ".zip", env=env, device="cpu",
                         tensorboard_log=os.path.join(run_dir, "tb"))
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=True)
        model = PPO("MlpPolicy", env, batch_size=1024, device="cpu", verbose=1,
                    policy_kwargs=dict(log_std_init=a.log_std_init),
                    tensorboard_log=os.path.join(run_dir, "tb"))
    # reset_num_timesteps=False keeps the step counter going when resuming
    model.learn(a.steps, reset_num_timesteps=not a.resume,
                callback=CheckpointCallback(max(500_000 // a.n_envs, 1), run_dir, save_vecnormalize=True))
    model.save(os.path.join(run_dir, "final"))
    env.save(os.path.join(run_dir, "vecnormalize.pkl"))   # needed at eval time

if __name__ == "__main__":
    main()
