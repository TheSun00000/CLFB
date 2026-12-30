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
CMD="python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=saved_models/tdj/walker_s3.pickle tasks=crawl lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/walker/ours1ken_fwd_s3/stage1_crawl; python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=models/ch2/walker/ours1ken_fwd_s3/stage1_crawl/fb_stage_1_crawl.pickle tasks=walk_backward lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/walker/ours1ken_fwd_s3/stage2_walk_backward; python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=models/ch2/walker/ours1ken_fwd_s3/stage2_walk_backward/fb_stage_1_walk_backward.pickle tasks=splits lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/walker/ours1ken_fwd_s3/stage3_splits; python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=models/ch2/walker/ours1ken_fwd_s3/stage3_splits/fb_stage_1_splits.pickle tasks=lf_jump lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/walker/ours1ken_fwd_s3/stage4_lf_jump; python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=models/ch2/walker/ours1ken_fwd_s3/stage4_lf_jump/fb_stage_1_lf_jump.pickle tasks=lie_down lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/walker/ours1ken_fwd_s3/stage5_lie_down"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=saved_models/tdj/walker_s3.pickle tasks=crawl lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/walker/ours1ken_fwd_s3/stage1_crawl
python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=models/ch2/walker/ours1ken_fwd_s3/stage1_crawl/fb_stage_1_crawl.pickle tasks=walk_backward lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/walker/ours1ken_fwd_s3/stage2_walk_backward
python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=models/ch2/walker/ours1ken_fwd_s3/stage2_walk_backward/fb_stage_1_walk_backward.pickle tasks=splits lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/walker/ours1ken_fwd_s3/stage3_splits
python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=models/ch2/walker/ours1ken_fwd_s3/stage3_splits/fb_stage_1_splits.pickle tasks=lf_jump lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/walker/ours1ken_fwd_s3/stage4_lf_jump
python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=models/ch2/walker/ours1ken_fwd_s3/stage4_lf_jump/fb_stage_1_lf_jump.pickle tasks=lie_down lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=3 model_dir=models/ch2/walker/ours1ken_fwd_s3/stage5_lie_down
