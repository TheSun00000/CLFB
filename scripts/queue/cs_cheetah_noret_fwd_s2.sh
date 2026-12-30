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
CMD="python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s2.pickle b_checkpoint=models/rt/cheetah_o1/noret_vel10_s2/fb_stage_1_vel10.pickle tasks=vel10 steps_per_stage=600000 num_evals=5 seed=2 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/cs/cheetah/noret_fwd_s2/stage1_vel10 multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1; python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s2.pickle b_checkpoint=models/ch/cheetah/noret_fwd_s2/stage2_kick_b/fb_stage_1_kick_b.pickle s2_prev=models/cs/cheetah/noret_fwd_s2/stage1_vel10/fb_multi.pickle tasks=kick_b steps_per_stage=600000 num_evals=5 seed=2 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/cs/cheetah/noret_fwd_s2/stage2_kick_b multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1; python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s2.pickle b_checkpoint=models/ch/cheetah/noret_fwd_s2/stage3_jump/fb_stage_1_jump.pickle s2_prev=models/cs/cheetah/noret_fwd_s2/stage2_kick_b/fb_multi.pickle tasks=jump steps_per_stage=600000 num_evals=5 seed=2 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/cs/cheetah/noret_fwd_s2/stage3_jump multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1; python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s2.pickle b_checkpoint=models/ch/cheetah/noret_fwd_s2/stage4_crawl/fb_stage_1_crawl.pickle s2_prev=models/cs/cheetah/noret_fwd_s2/stage3_jump/fb_multi.pickle tasks=crawl steps_per_stage=600000 num_evals=5 seed=2 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/cs/cheetah/noret_fwd_s2/stage4_crawl multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s2.pickle b_checkpoint=models/rt/cheetah_o1/noret_vel10_s2/fb_stage_1_vel10.pickle tasks=vel10 steps_per_stage=600000 num_evals=5 seed=2 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/cs/cheetah/noret_fwd_s2/stage1_vel10 multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1
python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s2.pickle b_checkpoint=models/ch/cheetah/noret_fwd_s2/stage2_kick_b/fb_stage_1_kick_b.pickle s2_prev=models/cs/cheetah/noret_fwd_s2/stage1_vel10/fb_multi.pickle tasks=kick_b steps_per_stage=600000 num_evals=5 seed=2 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/cs/cheetah/noret_fwd_s2/stage2_kick_b multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1
python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s2.pickle b_checkpoint=models/ch/cheetah/noret_fwd_s2/stage3_jump/fb_stage_1_jump.pickle s2_prev=models/cs/cheetah/noret_fwd_s2/stage2_kick_b/fb_multi.pickle tasks=jump steps_per_stage=600000 num_evals=5 seed=2 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/cs/cheetah/noret_fwd_s2/stage3_jump multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1
python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s2.pickle b_checkpoint=models/ch/cheetah/noret_fwd_s2/stage4_crawl/fb_stage_1_crawl.pickle s2_prev=models/cs/cheetah/noret_fwd_s2/stage3_jump/fb_multi.pickle tasks=crawl steps_per_stage=600000 num_evals=5 seed=2 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir=models/cs/cheetah/noret_fwd_s2/stage4_crawl multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1
