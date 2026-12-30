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
CMD="python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/rt/quadruped_o1/noret_high_s3/fb_stage_1_high.pickle tasks=high steps_per_stage=600000 num_evals=5 seed=3 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/cs/quadruped/noret_fwd_s3/stage1_high multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1; python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/ch/quadruped/noret_fwd_s3/stage2_up_vel/fb_stage_1_up_vel.pickle s2_prev=models/cs/quadruped/noret_fwd_s3/stage1_high/fb_multi.pickle tasks=up_vel steps_per_stage=600000 num_evals=5 seed=3 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/cs/quadruped/noret_fwd_s3/stage2_up_vel multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1; python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/ch/quadruped/noret_fwd_s3/stage3_walk/fb_stage_1_walk.pickle s2_prev=models/cs/quadruped/noret_fwd_s3/stage2_up_vel/fb_multi.pickle tasks=walk steps_per_stage=600000 num_evals=5 seed=3 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/cs/quadruped/noret_fwd_s3/stage3_walk multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1; python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/ch/quadruped/noret_fwd_s3/stage4_side_l/fb_stage_1_side_l.pickle s2_prev=models/cs/quadruped/noret_fwd_s3/stage3_walk/fb_multi.pickle tasks=side_l steps_per_stage=600000 num_evals=5 seed=3 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/cs/quadruped/noret_fwd_s3/stage4_side_l multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/rt/quadruped_o1/noret_high_s3/fb_stage_1_high.pickle tasks=high steps_per_stage=600000 num_evals=5 seed=3 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/cs/quadruped/noret_fwd_s3/stage1_high multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1
python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/ch/quadruped/noret_fwd_s3/stage2_up_vel/fb_stage_1_up_vel.pickle s2_prev=models/cs/quadruped/noret_fwd_s3/stage1_high/fb_multi.pickle tasks=up_vel steps_per_stage=600000 num_evals=5 seed=3 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/cs/quadruped/noret_fwd_s3/stage2_up_vel multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1
python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/ch/quadruped/noret_fwd_s3/stage3_walk/fb_stage_1_walk.pickle s2_prev=models/cs/quadruped/noret_fwd_s3/stage2_up_vel/fb_multi.pickle tasks=walk steps_per_stage=600000 num_evals=5 seed=3 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/cs/quadruped/noret_fwd_s3/stage3_walk multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1
python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/ch/quadruped/noret_fwd_s3/stage4_side_l/fb_stage_1_side_l.pickle s2_prev=models/cs/quadruped/noret_fwd_s3/stage3_walk/fb_multi.pickle tasks=side_l steps_per_stage=600000 num_evals=5 seed=3 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/cs/quadruped/noret_fwd_s3/stage4_side_l multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1
