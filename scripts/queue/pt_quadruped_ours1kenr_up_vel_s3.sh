#!/bin/bash
#SBATCH --output=.slurm_logs/%x_%j.out
#SBATCH --error=.slurm_logs/%x_%j.err
#SBATCH --time=1:00:00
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
CMD="python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/rt/quadruped_o1/ours1ken_up_vel_s3/fb_stage_1_up_vel.pickle tasks=up_vel multi_task_frac=0.25 steps_per_stage=200000 num_evals=5 seed=3 model_dir=models/pt/quadruped/ours1kenr_up_vel_s3 s2_ridge=auto"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/rt/quadruped_o1/ours1ken_up_vel_s3/fb_stage_1_up_vel.pickle tasks=up_vel multi_task_frac=0.25 steps_per_stage=200000 num_evals=5 seed=3 model_dir=models/pt/quadruped/ours1kenr_up_vel_s3 s2_ridge=auto
