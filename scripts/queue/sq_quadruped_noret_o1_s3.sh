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
CMD="python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/ch2/quadruped/noret_fwd_s3/stage1_spin/fb_stage_1_spin.pickle tasks=spin steps_per_stage=500000 num_evals=5 seed=3 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/quadruped/noret_o1_s3/pi1_spin; python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/ch2/quadruped/noret_fwd_s3/stage2_sidestep/fb_stage_1_sidestep.pickle s2_prev=models/sq/quadruped/noret_o1_s3/pi1_spin/fb_multi.pickle tasks=sidestep steps_per_stage=500000 num_evals=5 seed=3 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/quadruped/noret_o1_s3/pi2_sidestep; python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/ch2/quadruped/noret_fwd_s3/stage3_walk_backward/fb_stage_1_walk_backward.pickle s2_prev=models/sq/quadruped/noret_o1_s3/pi2_sidestep/fb_multi.pickle tasks=walk_backward steps_per_stage=500000 num_evals=5 seed=3 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/quadruped/noret_o1_s3/pi3_walk_backward; python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/ch2/quadruped/noret_fwd_s3/stage4_high/fb_stage_1_high.pickle s2_prev=models/sq/quadruped/noret_o1_s3/pi3_walk_backward/fb_multi.pickle tasks=high steps_per_stage=500000 num_evals=5 seed=3 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/quadruped/noret_o1_s3/pi4_high"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/ch2/quadruped/noret_fwd_s3/stage1_spin/fb_stage_1_spin.pickle tasks=spin steps_per_stage=500000 num_evals=5 seed=3 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/quadruped/noret_o1_s3/pi1_spin
python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/ch2/quadruped/noret_fwd_s3/stage2_sidestep/fb_stage_1_sidestep.pickle s2_prev=models/sq/quadruped/noret_o1_s3/pi1_spin/fb_multi.pickle tasks=sidestep steps_per_stage=500000 num_evals=5 seed=3 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/quadruped/noret_o1_s3/pi2_sidestep
python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/ch2/quadruped/noret_fwd_s3/stage3_walk_backward/fb_stage_1_walk_backward.pickle s2_prev=models/sq/quadruped/noret_o1_s3/pi2_sidestep/fb_multi.pickle tasks=walk_backward steps_per_stage=500000 num_evals=5 seed=3 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/quadruped/noret_o1_s3/pi3_walk_backward
python fb_onetask_tdj.py stage=2 env_name=quadruped checkpoint=saved_models/tdj/quadruped_s3.pickle b_checkpoint=models/ch2/quadruped/noret_fwd_s3/stage4_high/fb_stage_1_high.pickle s2_prev=models/sq/quadruped/noret_o1_s3/pi3_walk_backward/fb_multi.pickle tasks=high steps_per_stage=500000 num_evals=5 seed=3 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/quadruped/noret_o1_s3/pi4_high
