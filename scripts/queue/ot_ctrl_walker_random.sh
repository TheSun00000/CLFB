#!/bin/bash
#SBATCH --output=.slurm_logs/%x_%j.out
#SBATCH --error=.slurm_logs/%x_%j.err
#SBATCH --time=1:00:00
#SBATCH --exclude=jean-zay-iam26
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --account=vcj@v100
#SBATCH --qos=qos_gpu-dev

module purge
module load arch/a100
module load pytorch-gpu/py3/2.4.0
module unload cudnn
module load cudnn/9.8.0.87-cuda
conda activate jax_env

CKPT=models/2026-10-29_14-44-51_FBpretrain-walker/fb_agent_latest.pickle
CMD="python fb_continual_temp.py env_name=walker checkpoint=models/2026-10-29_14-44-51_FBpretrain-walker/fb_agent_latest.pickle tasks=stand,run,flip,supine,jump_any,kick_l,split,flamingo_r bench=final num_evals=20 ridge=0 eval_ckpt=models/2026-10-29_14-44-51_FBpretrain-walker/fb_agent_latest.pickle eval_z=random model_dir=models/ot/walker/ctrl_random"
echo "Running: $CMD"
mkdir -p models logs
python fb_continual_temp.py env_name=walker checkpoint=models/2026-10-29_14-44-51_FBpretrain-walker/fb_agent_latest.pickle tasks=stand,run,flip,supine,jump_any,kick_l,split,flamingo_r bench=final num_evals=20 ridge=0 eval_ckpt=models/2026-10-29_14-44-51_FBpretrain-walker/fb_agent_latest.pickle eval_z=random model_dir=models/ot/walker/ctrl_random
