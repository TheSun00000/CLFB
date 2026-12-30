#!/bin/bash
#SBATCH --output=.slurm_logs/%x_%j.out
#SBATCH --error=.slurm_logs/%x_%j.err
#SBATCH --time=2:00:00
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
CMD="python fb_onetask_tdj.py stage=1 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s1.pickle tasks=high joint_tasks=up_vel,walk,side_l steps_per_stage=120000 lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=1 model_dir=models/ch/quadruped/joint_s1; python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s1.pickle b_checkpoint=models/ch/quadruped/joint_s1/fb_stage_1_high.pickle tasks=side_l steps_per_stage=2000000 num_evals=5 seed=1 s2_scratch=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=100 eval_dense_until=0 eval_diag=1 model_dir=models/sc/quadruped/joint_s1"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=1 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s1.pickle tasks=high joint_tasks=up_vel,walk,side_l steps_per_stage=120000 lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=1 model_dir=models/ch/quadruped/joint_s1
python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s1.pickle b_checkpoint=models/ch/quadruped/joint_s1/fb_stage_1_high.pickle tasks=side_l steps_per_stage=2000000 num_evals=5 seed=1 s2_scratch=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=100 eval_dense_until=0 eval_diag=1 model_dir=models/sc/quadruped/joint_s1
