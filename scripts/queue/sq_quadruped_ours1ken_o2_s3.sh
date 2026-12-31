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
CMD="python fb_onetask_tdj.py stage=1 env_name=quadruped checkpoint=models/rt/quadruped_o1/ours1ken_high_s3/fb_stage_1_high.pickle tasks=walk_backward lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/sq/quadruped/ours1ken_o2_s3/b2_walk_backward; python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/sq/quadruped/ours1ken_o2_s3/b2_walk_backward/fb_stage_1_walk_backward.pickle s2_prev=models/ft5/quadruped/one_high_ours1ken_s3/fb_multi.pickle tasks=walk_backward steps_per_stage=500000 num_evals=5 seed=3 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/quadruped/ours1ken_o2_s3/pi2_walk_backward; python fb_onetask_tdj.py stage=1 env_name=quadruped checkpoint=models/sq/quadruped/ours1ken_o2_s3/b2_walk_backward/fb_stage_1_walk_backward.pickle tasks=sidestep lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/sq/quadruped/ours1ken_o2_s3/b3_sidestep; python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/sq/quadruped/ours1ken_o2_s3/b3_sidestep/fb_stage_1_sidestep.pickle s2_prev=models/sq/quadruped/ours1ken_o2_s3/pi2_walk_backward/fb_multi.pickle tasks=sidestep steps_per_stage=500000 num_evals=5 seed=3 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/quadruped/ours1ken_o2_s3/pi3_sidestep; python fb_onetask_tdj.py stage=1 env_name=quadruped checkpoint=models/sq/quadruped/ours1ken_o2_s3/b3_sidestep/fb_stage_1_sidestep.pickle tasks=spin lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/sq/quadruped/ours1ken_o2_s3/b4_spin; python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/sq/quadruped/ours1ken_o2_s3/b4_spin/fb_stage_1_spin.pickle s2_prev=models/sq/quadruped/ours1ken_o2_s3/pi3_sidestep/fb_multi.pickle tasks=spin steps_per_stage=500000 num_evals=5 seed=3 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/quadruped/ours1ken_o2_s3/pi4_spin"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=1 env_name=quadruped checkpoint=models/rt/quadruped_o1/ours1ken_high_s3/fb_stage_1_high.pickle tasks=walk_backward lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/sq/quadruped/ours1ken_o2_s3/b2_walk_backward
python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/sq/quadruped/ours1ken_o2_s3/b2_walk_backward/fb_stage_1_walk_backward.pickle s2_prev=models/ft5/quadruped/one_high_ours1ken_s3/fb_multi.pickle tasks=walk_backward steps_per_stage=500000 num_evals=5 seed=3 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/quadruped/ours1ken_o2_s3/pi2_walk_backward
python fb_onetask_tdj.py stage=1 env_name=quadruped checkpoint=models/sq/quadruped/ours1ken_o2_s3/b2_walk_backward/fb_stage_1_walk_backward.pickle tasks=sidestep lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/sq/quadruped/ours1ken_o2_s3/b3_sidestep
python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/sq/quadruped/ours1ken_o2_s3/b3_sidestep/fb_stage_1_sidestep.pickle s2_prev=models/sq/quadruped/ours1ken_o2_s3/pi2_walk_backward/fb_multi.pickle tasks=sidestep steps_per_stage=500000 num_evals=5 seed=3 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/quadruped/ours1ken_o2_s3/pi3_sidestep
python fb_onetask_tdj.py stage=1 env_name=quadruped checkpoint=models/sq/quadruped/ours1ken_o2_s3/b3_sidestep/fb_stage_1_sidestep.pickle tasks=spin lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/sq/quadruped/ours1ken_o2_s3/b4_spin
python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/sq/quadruped/ours1ken_o2_s3/b4_spin/fb_stage_1_spin.pickle s2_prev=models/sq/quadruped/ours1ken_o2_s3/pi3_sidestep/fb_multi.pickle tasks=spin steps_per_stage=500000 num_evals=5 seed=3 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/quadruped/ours1ken_o2_s3/pi4_spin
