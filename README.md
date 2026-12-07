# ML Walking Project

Reinforcement learning (PPO, Stable-Baselines3) for a four-legged robot in MuJoCo. Goals:
stand, walk in a commanded direction, and build a Gradio / Hugging Face demo.

## Setup (local)

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Train on Unity (Slurm)

### One-time setup on Unity

```bash
module load conda/latest
conda activate walker
mkdir -p logs
```

### Each session

```bash
cd ~/ondemand/data/sys/myjobs/projects/default/1/ML-Walking-Project
module load conda/latest
conda activate walker
git pull
```

### Submit a job

Never run `train.py` directly on the login node. Submit it with `sbatch`. Anything typed after the
script name is passed on to `train.py`, and a later option overrides the defaults in the script.

```bash
# new run (defaults: 16 cores, 1,000,000 steps)
sbatch slurm/train.sbatch

# new run with a different number of steps
sbatch slurm/train.sbatch --steps 5000000

# use a different config file
sbatch slurm/train.sbatch --config configs/other_experiment.yaml

# resume from a previous run (replace 2796055 with the previous job number)
sbatch slurm/train.sbatch --resume outputs/run_2796055/final --resume-stats outputs/run_2796055/vecnormalize.pkl

# short test: 4 cores, 30 minutes, 20,000 steps
sbatch -c 4 -t 00:30:00 slurm/train.sbatch --steps 20000
```

Resource options (`-c`, `-t`, `--mem`) go before `slurm/train.sbatch`. Training options go after it.

### Monitor a job

```bash
squeue --me
tail -f logs/hexapod-ppo-<jobid>.out
scancel <jobid>
```

`PD` means the job is waiting in the queue and `R` means it is running. The log file only appears once
the job starts. The job keeps running if the terminal disconnects.

## Get the results

Each run saves to `outputs/run_<jobid>/` on Unity: `final.zip`, `vecnormalize.pkl`, checkpoints, `tb/`
and a copy of the config. Pack the useful files and download them from the Unity OnDemand file browser:

```bash
cd outputs
tar -czf run_<jobid>.tar.gz run_<jobid>/final.zip run_<jobid>/vecnormalize.pkl run_<jobid>/tb run_<jobid>/*.yaml
```

Unpack into `outputs/` on your laptop:

```bash
tar -xzf run_<jobid>.tar.gz -C outputs
```

## View results

Training curves:

```bash
tensorboard --logdir outputs/tb
```

Watch the trained policy in a MuJoCo window:

```bash
python eval.py outputs
python eval.py outputs rl_model_500000_steps    # a specific checkpoint
```

## Project layout

| Path | What it is |
|---|---|
| `envs/Basic_crab_V1.py` | MuJoCo environment (reward, observations, termination) |
| `models/` | Robot XML models |
| `configs/6_leg_walk.yaml` | Environment settings |
| `train.py`, `eval.py` | Training and evaluation scripts |
| `slurm/train.sbatch` | Unity job script |
| `Logbook/Logbook.md` | Experiment log |