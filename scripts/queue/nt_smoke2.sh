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
CMD="python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle multi_task_frac=0 num_evals=5 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 b_checkpoint=models/rt/walker_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl steps_per_stage=3000 eval_rollouts=0 eval_each_steps=0 eval_dense_until=0 model_dir=models/nt/smoke/a; python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle multi_task_frac=0.25 num_evals=5 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 b_checkpoint=models/rt/walker_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl steps_per_stage=3000 eval_each_steps=0 eval_dense_until=0 model_dir=models/nt/smoke/b s2_train_w=1 s2_keep=1 s2_task_noise=0.3 s2_sv_floor=0.5; python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle multi_task_frac=0.25 num_evals=5 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 b_checkpoint=models/rt/walker_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl steps_per_stage=3000 eval_each_steps=0 eval_dense_until=0 model_dir=models/nt/smoke/c s2_prev=models/nt/smoke/b/fb_multi.pickle s2_keep=1000"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle multi_task_frac=0 num_evals=5 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 b_checkpoint=models/rt/walker_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl steps_per_stage=3000 eval_rollouts=0 eval_each_steps=0 eval_dense_until=0 model_dir=models/nt/smoke/a
python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle multi_task_frac=0.25 num_evals=5 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 b_checkpoint=models/rt/walker_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl steps_per_stage=3000 eval_each_steps=0 eval_dense_until=0 model_dir=models/nt/smoke/b s2_train_w=1 s2_keep=1 s2_task_noise=0.3 s2_sv_floor=0.5
python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle multi_task_frac=0.25 num_evals=5 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 b_checkpoint=models/rt/walker_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl steps_per_stage=3000 eval_each_steps=0 eval_dense_until=0 model_dir=models/nt/smoke/c s2_prev=models/nt/smoke/b/fb_multi.pickle s2_keep=1000
