#!/bin/bash
#SBATCH --output=.slurm_logs/%x_%j.out
#SBATCH --error=.slurm_logs/%x_%j.err
#SBATCH --time=1:00:00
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
CMD="python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_one_leg_balance_s1/fb_stage_1_one_leg_balance.pickle tasks=one_leg_balance multi_task_frac=0 steps_per_stage=200000 num_evals=5 seed=1 model_dir=models/pt/walker/ours1kenrufbw_one_leg_balance_s1 s2_ridge=auto s2_loss=fb s2_train_w=1"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_one_leg_balance_s1/fb_stage_1_one_leg_balance.pickle tasks=one_leg_balance multi_task_frac=0 steps_per_stage=200000 num_evals=5 seed=1 model_dir=models/pt/walker/ours1kenrufbw_one_leg_balance_s1 s2_ridge=auto s2_loss=fb s2_train_w=1
