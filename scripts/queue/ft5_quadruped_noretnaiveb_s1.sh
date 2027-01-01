#!/bin/bash
#SBATCH --output=.slurm_logs/%x_%j.out
#SBATCH --error=.slurm_logs/%x_%j.err
#SBATCH --time=2:00:00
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
CMD="python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s1.pickle b_checkpoint=models/ch2/quadruped/one_noret_s1/walk_backward/fb_stage_1_walk_backward.pickle s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 tasks=walk_backward steps_per_stage=500000 num_evals=5 seed=1 s2_loss=fb multi_task_frac=1 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/ft5/quadruped/one_walk_backward_noretnaive_s1; python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s1.pickle b_checkpoint=models/rt/quadruped_o1/noret_high_s1/fb_stage_1_high.pickle s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 tasks=high steps_per_stage=500000 num_evals=5 seed=1 s2_loss=fb multi_task_frac=1 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/ft5/quadruped/one_high_noretnaive_s1"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s1.pickle b_checkpoint=models/ch2/quadruped/one_noret_s1/walk_backward/fb_stage_1_walk_backward.pickle s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 tasks=walk_backward steps_per_stage=500000 num_evals=5 seed=1 s2_loss=fb multi_task_frac=1 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/ft5/quadruped/one_walk_backward_noretnaive_s1
python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s1.pickle b_checkpoint=models/rt/quadruped_o1/noret_high_s1/fb_stage_1_high.pickle s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 tasks=high steps_per_stage=500000 num_evals=5 seed=1 s2_loss=fb multi_task_frac=1 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/ft5/quadruped/one_high_noretnaive_s1
