#!/bin/bash
#SBATCH --output=.slurm_logs/%x_%j.out
#SBATCH --error=.slurm_logs/%x_%j.err
#SBATCH --time=1:55:00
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
CMD="python fb_onetask.py stage=1 env_name=walker checkpoint=models/2026-10-29_14-44-51_FBpretrain-walker/fb_agent_latest.pickle tasks=flamingo_r mu_b=0 mu_q=0 lr_coef=3 eval_rollouts=0 model_dir=models/ot/walker/bnoret_flamingo_r_s2; python fb_onetask.py stage=2 env_name=walker checkpoint=models/2026-10-29_14-44-51_FBpretrain-walker/fb_agent_latest.pickle tasks=flamingo_r num_evals=10 b_checkpoint=models/ot/walker/bnoret_flamingo_r_s2/fb_stage_1_flamingo_r.pickle multi_task_frac=0.5 model_dir=models/ot/walker/bnoret_flamingo_r_s2_ft"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask.py stage=1 env_name=walker checkpoint=models/2026-10-29_14-44-51_FBpretrain-walker/fb_agent_latest.pickle tasks=flamingo_r mu_b=0 mu_q=0 lr_coef=3 eval_rollouts=0 model_dir=models/ot/walker/bnoret_flamingo_r_s2
python fb_onetask.py stage=2 env_name=walker checkpoint=models/2026-10-29_14-44-51_FBpretrain-walker/fb_agent_latest.pickle tasks=flamingo_r num_evals=10 b_checkpoint=models/ot/walker/bnoret_flamingo_r_s2/fb_stage_1_flamingo_r.pickle multi_task_frac=0.5 model_dir=models/ot/walker/bnoret_flamingo_r_s2_ft
