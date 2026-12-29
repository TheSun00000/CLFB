#!/bin/bash
#SBATCH --output=.slurm_logs/%x_%j.out
#SBATCH --error=.slurm_logs/%x_%j.err
#SBATCH --time=0:30:00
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
CMD="python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl multi_task_frac=0.25 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_rollouts=0 eval_baseline=0 eval_each_steps=0 eval_dense_until=0 steps_per_stage=3000 s2_keep=1000 lr=1e-8 model_dir=models/nt/smoke/d; python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl multi_task_frac=0.25 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_rollouts=0 eval_baseline=0 eval_each_steps=0 eval_dense_until=0 steps_per_stage=20000 s2_keep=1000 model_dir=models/nt/smoke/e; python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl multi_task_frac=0.25 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_rollouts=0 eval_baseline=0 eval_each_steps=0 eval_dense_until=0 steps_per_stage=20000 s2_keep=1000 lr=1e-5 model_dir=models/nt/smoke/f; python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl multi_task_frac=0.25 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_rollouts=0 eval_baseline=0 eval_each_steps=0 eval_dense_until=0 steps_per_stage=20000 s2_keep=10 model_dir=models/nt/smoke/g; python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl multi_task_frac=0.25 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_rollouts=0 eval_baseline=0 eval_each_steps=0 eval_dense_until=0 steps_per_stage=20000 s2_keep=1e-9 model_dir=models/nt/smoke/h"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl multi_task_frac=0.25 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_rollouts=0 eval_baseline=0 eval_each_steps=0 eval_dense_until=0 steps_per_stage=3000 s2_keep=1000 lr=1e-8 model_dir=models/nt/smoke/d
python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl multi_task_frac=0.25 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_rollouts=0 eval_baseline=0 eval_each_steps=0 eval_dense_until=0 steps_per_stage=20000 s2_keep=1000 model_dir=models/nt/smoke/e
python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl multi_task_frac=0.25 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_rollouts=0 eval_baseline=0 eval_each_steps=0 eval_dense_until=0 steps_per_stage=20000 s2_keep=1000 lr=1e-5 model_dir=models/nt/smoke/f
python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl multi_task_frac=0.25 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_rollouts=0 eval_baseline=0 eval_each_steps=0 eval_dense_until=0 steps_per_stage=20000 s2_keep=10 model_dir=models/nt/smoke/g
python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl multi_task_frac=0.25 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_rollouts=0 eval_baseline=0 eval_each_steps=0 eval_dense_until=0 steps_per_stage=20000 s2_keep=1e-9 model_dir=models/nt/smoke/h
