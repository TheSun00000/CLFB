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
CMD="python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s1.pickle b_checkpoint=models/rt/cheetah_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl steps_per_stage=20000 num_evals=5 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=10 eval_dense_until=0 multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1 eval_diag=1 model_dir=models/nt/smoke/off4; python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s1.pickle b_checkpoint=models/rt/cheetah_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl steps_per_stage=20000 num_evals=5 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=10 eval_dense_until=0 multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1 eval_diag=1 model_dir=models/nt/smoke/on4 s2_bc=0.2 s2_tau=0.005 s2_bs=4096"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s1.pickle b_checkpoint=models/rt/cheetah_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl steps_per_stage=20000 num_evals=5 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=10 eval_dense_until=0 multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1 eval_diag=1 model_dir=models/nt/smoke/off4
python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s1.pickle b_checkpoint=models/rt/cheetah_o1/ours1ken_crawl_s1/fb_stage_1_crawl.pickle tasks=crawl steps_per_stage=20000 num_evals=5 seed=1 s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=10 eval_dense_until=0 multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1 eval_diag=1 model_dir=models/nt/smoke/on4 s2_bc=0.2 s2_tau=0.005 s2_bs=4096
