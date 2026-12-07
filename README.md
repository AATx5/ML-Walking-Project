# ML-Walking-Project


Reinforcement learning (PPO, Stable-Baselines3) for a four-legged robot in MuJoCo. Goals:
stand, walk in a commanded direction, and a Gradio / Hugging Face demo.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Train on Unity (Slurm)

Log in, then from the repo folder:

```bash
module load conda/latest
conda activate walker
git pull
sbatch slurm/train.sbatch
```

Check the job and its log:

```bash
squeue --me
tail -f logs/hexapod-ppo-<jobid>.out
```

### New run

The last line of `slurm/train.sbatch` should be:

```bash
python train.py --run-name "run_${SLURM_JOB_ID}" --n-envs $SLURM_CPUS_PER_TASK --steps ${STEPS:-1000000}
```

### Resume from a previous run

Add the two resume flags, replacing `###` with the previous run number:

```bash
python train.py --run-name "run_${SLURM_JOB_ID}" --n-envs $SLURM_CPUS_PER_TASK --steps ${STEPS:-1000000} --resume outputs/run_###/final --resume-stats outputs/run_###/vecnormalize.pkl
```

## Results and evaluation

Download `outputs/run_<jobid>/` from Unity, then view training curves:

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