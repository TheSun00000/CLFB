#!/bin/bash
#SBATCH --output=.slurm_logs/%x_%j.out
#SBATCH --error=.slurm_logs/%x_%j.err
#SBATCH --time=1:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH --account=vcj@h100
#SBATCH -C h100
#SBATCH --qos=qos_gpu_h100-dev

module purge
module load arch/h100
module load pytorch-gpu/py3/2.4.0
module unload cudnn
module load cudnn/9.8.0.87-cuda
conda activate jax_env

CKPT=models/2026-10-29_14-44-51_FBpretrain-walker/fb_agent_latest.pickle
CMD="python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s2.pickle b_checkpoint=models/nt/cheetah/B_vel10-kick_b_s2/fb_stage_1_kick_b.pickle s2_prev=models/nt/cheetah/f25wfr_vel10_s2/fb_multi.pickle tasks=kick_b steps_per_stage=600000 num_evals=5 seed=2 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/nt/cheetah/f25wfr_vel10-kick_b_s2 multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s2.pickle b_checkpoint=models/nt/cheetah/B_vel10-kick_b_s2/fb_stage_1_kick_b.pickle s2_prev=models/nt/cheetah/f25wfr_vel10_s2/fb_multi.pickle tasks=kick_b steps_per_stage=600000 num_evals=5 seed=2 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/nt/cheetah/f25wfr_vel10-kick_b_s2 multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1
