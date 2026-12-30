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
CMD="python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=models/rt/walker_o1/ours1ken_kick_l_s2/fb_stage_1_kick_l.pickle tasks=crawl lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/walker/ours1ken_rev_s2/stage2_crawl; python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=models/ch/walker/ours1ken_rev_s2/stage2_crawl/fb_stage_1_crawl.pickle tasks=one_leg_balance lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/walker/ours1ken_rev_s2/stage3_one_leg_balance; python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=models/ch/walker/ours1ken_rev_s2/stage3_one_leg_balance/fb_stage_1_one_leg_balance.pickle tasks=run lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/walker/ours1ken_rev_s2/stage4_run"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=models/rt/walker_o1/ours1ken_kick_l_s2/fb_stage_1_kick_l.pickle tasks=crawl lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/walker/ours1ken_rev_s2/stage2_crawl
python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=models/ch/walker/ours1ken_rev_s2/stage2_crawl/fb_stage_1_crawl.pickle tasks=one_leg_balance lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/walker/ours1ken_rev_s2/stage3_one_leg_balance
python fb_onetask_tdj.py stage=1 env_name=walker checkpoint=models/ch/walker/ours1ken_rev_s2/stage3_one_leg_balance/fb_stage_1_one_leg_balance.pickle tasks=run lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/walker/ours1ken_rev_s2/stage4_run
