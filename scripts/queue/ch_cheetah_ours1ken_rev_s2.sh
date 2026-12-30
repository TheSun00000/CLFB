#!/bin/bash
#SBATCH --output=.slurm_logs/%x_%j.out
#SBATCH --error=.slurm_logs/%x_%j.err
#SBATCH --time=0:45:00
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
CMD="python fb_onetask_tdj.py stage=1 env_name=cheetah checkpoint=models/rt/cheetah_o1/ours1ken_crawl_s2/fb_stage_1_crawl.pickle tasks=jump lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/cheetah/ours1ken_rev_s2/stage2_jump; python fb_onetask_tdj.py stage=1 env_name=cheetah checkpoint=models/ch/cheetah/ours1ken_rev_s2/stage2_jump/fb_stage_1_jump.pickle tasks=kick_b lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/cheetah/ours1ken_rev_s2/stage3_kick_b; python fb_onetask_tdj.py stage=1 env_name=cheetah checkpoint=models/ch/cheetah/ours1ken_rev_s2/stage3_kick_b/fb_stage_1_kick_b.pickle tasks=vel10 lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/cheetah/ours1ken_rev_s2/stage4_vel10"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=1 env_name=cheetah checkpoint=models/rt/cheetah_o1/ours1ken_crawl_s2/fb_stage_1_crawl.pickle tasks=jump lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/cheetah/ours1ken_rev_s2/stage2_jump
python fb_onetask_tdj.py stage=1 env_name=cheetah checkpoint=models/ch/cheetah/ours1ken_rev_s2/stage2_jump/fb_stage_1_jump.pickle tasks=kick_b lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/cheetah/ours1ken_rev_s2/stage3_kick_b
python fb_onetask_tdj.py stage=1 env_name=cheetah checkpoint=models/ch/cheetah/ours1ken_rev_s2/stage3_kick_b/fb_stage_1_kick_b.pickle tasks=vel10 lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/cheetah/ours1ken_rev_s2/stage4_vel10
