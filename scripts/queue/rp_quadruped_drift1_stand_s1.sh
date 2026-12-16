#!/bin/bash
#SBATCH --output=.slurm_logs/%x_%j.out
#SBATCH --error=.slurm_logs/%x_%j.err
#SBATCH --time=0:45:00
#SBATCH --exclude=jean-zay-iam26
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --account=vcj@a100
#SBATCH -C a100
#SBATCH --qos=qos_gpu_a100-dev

module purge
module load arch/a100
module load pytorch-gpu/py3/2.4.0
module unload cudnn
module load cudnn/9.8.0.87-cuda
conda activate jax_env

CKPT=models/2026-10-29_14-44-51_FBpretrain-walker/fb_agent_latest.pickle
CMD="python fb_onetask.py stage=1 env_name=quadruped checkpoint=models/2026-12-16_03-30-12_FBpretrain-quadruped/fb_agent_latest.pickle tasks=stand lam=0 mu_b=0 mu_q=0 lr_coef=3 eval_rollouts=0 ortho_coef=1 seed=1 model_dir=models/rp/quadruped/drift1_stand_s1"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask.py stage=1 env_name=quadruped checkpoint=models/2026-12-16_03-30-12_FBpretrain-quadruped/fb_agent_latest.pickle tasks=stand lam=0 mu_b=0 mu_q=0 lr_coef=3 eval_rollouts=0 ortho_coef=1 seed=1 model_dir=models/rp/quadruped/drift1_stand_s1
