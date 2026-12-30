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
CMD="python fb_onetask_tdj.py stage=1 env_name=quadruped checkpoint=models/rt/quadruped_o1/ours1ken_high_s2/fb_stage_1_high.pickle tasks=up_vel lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/quadruped/ours1ken_fwd_s2/stage2_up_vel; python fb_onetask_tdj.py stage=1 env_name=quadruped checkpoint=models/ch/quadruped/ours1ken_fwd_s2/stage2_up_vel/fb_stage_1_up_vel.pickle tasks=walk lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/quadruped/ours1ken_fwd_s2/stage3_walk; python fb_onetask_tdj.py stage=1 env_name=quadruped checkpoint=models/ch/quadruped/ours1ken_fwd_s2/stage3_walk/fb_stage_1_walk.pickle tasks=side_l lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/quadruped/ours1ken_fwd_s2/stage4_side_l"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=1 env_name=quadruped checkpoint=models/rt/quadruped_o1/ours1ken_high_s2/fb_stage_1_high.pickle tasks=up_vel lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/quadruped/ours1ken_fwd_s2/stage2_up_vel
python fb_onetask_tdj.py stage=1 env_name=quadruped checkpoint=models/ch/quadruped/ours1ken_fwd_s2/stage2_up_vel/fb_stage_1_up_vel.pickle tasks=walk lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/quadruped/ours1ken_fwd_s2/stage3_walk
python fb_onetask_tdj.py stage=1 env_name=quadruped checkpoint=models/ch/quadruped/ours1ken_fwd_s2/stage3_walk/fb_stage_1_walk.pickle tasks=side_l lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3 eval_rollouts=0 seed=2 model_dir=models/ch/quadruped/ours1ken_fwd_s2/stage4_side_l
