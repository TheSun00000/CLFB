#!/bin/bash
#SBATCH --output=.slurm_logs/%x_%j.out
#SBATCH --error=.slurm_logs/%x_%j.err
#SBATCH --time=0:30:00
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
CMD="python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours_run_s1/fb_stage_1_run.pickle tasks=run steps_per_stage=10000 eval_each_steps=5 eval_dense_until=10 num_evals=2 seed=1 model_dir=models/s2smoke/walker"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours_run_s1/fb_stage_1_run.pickle tasks=run steps_per_stage=10000 eval_each_steps=5 eval_dense_until=10 num_evals=2 seed=1 model_dir=models/s2smoke/walker
