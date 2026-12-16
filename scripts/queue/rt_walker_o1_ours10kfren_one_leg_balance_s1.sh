#!/bin/bash
#SBATCH --output=.slurm_logs/%x_%j.out
#SBATCH --error=.slurm_logs/%x_%j.err
#SBATCH --time=0:10:00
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
CMD="python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle tasks=one_leg_balance lam=100 mu_b=10000 ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=1 model_dir=models/rt/walker_o1/ours10kfren_one_leg_balance_s1 rec_readout=free rb_z=energy"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle tasks=one_leg_balance lam=100 mu_b=10000 ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=1 model_dir=models/rt/walker_o1/ours10kfren_one_leg_balance_s1 rec_readout=free rb_z=energy
