#!/bin/bash
#SBATCH --output=.slurm_logs/%x_%j.out
#SBATCH --error=.slurm_logs/%x_%j.err
#SBATCH --time=0:20:00
#SBATCH --exclude=jean-zay-iam26
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --account=vcj@v100
#SBATCH --qos=qos_gpu-dev

module purge
module load arch/a100
module load pytorch-gpu/py3/2.4.0
module unload cudnn
module load cudnn/9.8.0.87-cuda
conda activate jax_env

CKPT=models/2026-10-29_14-44-51_FBpretrain-walker/fb_agent_latest.pickle
CMD="python fb_onetask_tdj.py stage=0 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s1.pickle seed=1 num_evals=10 eval_rollouts=0"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=0 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s1.pickle seed=1 num_evals=10 eval_rollouts=0
