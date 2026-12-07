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
    p.add_argument("--resume", default=None)          # e.g. outputs/run_2796055/final
    p.add_argument("--resume-stats", default=None)    # e.g. outputs/run_2796055/vecnormalize.pkl
    a = p.parse_args()

    run_dir = os.path.join("outputs", a.run_name)
    os.makedirs(run_dir, exist_ok=True)
    shutil.copy(a.config, run_dir)          # keeps config with the results

    kwargs = yaml.safe_load(open(a.config))

    def make_env():
        return gym.wrappers.TimeLimit(SpiderEnv(**kwargs), max_episode_steps=2000)

    env = make_vec_env(make_env, n_envs=a.n_envs, vec_env_cls=SubprocVecEnv)
    if a.resume:
        env = VecNormalize.load(a.resume_stats, env)
        model = PPO.load(a.resume, env=env, device="cpu",
                         tensorboard_log=os.path.join(run_dir, "tb"))
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=True)
        model = PPO("MlpPolicy", env, device="cpu", verbose=1,
                    tensorboard_log=os.path.join(run_dir, "tb"))
    model.learn(a.steps, callback=CheckpointCallback(max(500_000 // a.n_envs, 1), run_dir, save_vecnormalize=True))
    model.save(os.path.join(run_dir, "final"))
    env.save(os.path.join(run_dir, "vecnormalize.pkl"))   # needed at eval time

if __name__ == "__main__":
    main()
