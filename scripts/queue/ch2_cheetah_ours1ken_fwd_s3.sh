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
CMD="python fb_onetask_tdj.py stage=1 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s3.pickle tasks=crawl lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/cheetah/ours1ken_fwd_s3/stage1_crawl; python fb_onetask_tdj.py stage=1 env_name=cheetah checkpoint=models/ch2/cheetah/ours1ken_fwd_s3/stage1_crawl/fb_stage_1_crawl.pickle tasks=lf_jump lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/cheetah/ours1ken_fwd_s3/stage2_lf_jump; python fb_onetask_tdj.py stage=1 env_name=cheetah checkpoint=models/ch2/cheetah/ours1ken_fwd_s3/stage2_lf_jump/fb_stage_1_lf_jump.pickle tasks=stand_back lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/cheetah/ours1ken_fwd_s3/stage3_stand_back; python fb_onetask_tdj.py stage=1 env_name=cheetah checkpoint=models/ch2/cheetah/ours1ken_fwd_s3/stage3_stand_back/fb_stage_1_stand_back.pickle tasks=lie_on_back lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/cheetah/ours1ken_fwd_s3/stage4_lie_on_back"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=1 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s3.pickle tasks=crawl lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/cheetah/ours1ken_fwd_s3/stage1_crawl
python fb_onetask_tdj.py stage=1 env_name=cheetah checkpoint=models/ch2/cheetah/ours1ken_fwd_s3/stage1_crawl/fb_stage_1_crawl.pickle tasks=lf_jump lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/cheetah/ours1ken_fwd_s3/stage2_lf_jump
python fb_onetask_tdj.py stage=1 env_name=cheetah checkpoint=models/ch2/cheetah/ours1ken_fwd_s3/stage2_lf_jump/fb_stage_1_lf_jump.pickle tasks=stand_back lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/cheetah/ours1ken_fwd_s3/stage3_stand_back
python fb_onetask_tdj.py stage=1 env_name=cheetah checkpoint=models/ch2/cheetah/ours1ken_fwd_s3/stage3_stand_back/fb_stage_1_stand_back.pickle tasks=lie_on_back lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/cheetah/ours1ken_fwd_s3/stage4_lie_on_back
