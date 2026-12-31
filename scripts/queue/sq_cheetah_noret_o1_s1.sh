#!/bin/bash
#SBATCH --output=.slurm_logs/%x_%j.out
#SBATCH --error=.slurm_logs/%x_%j.err
#SBATCH --time=2:00:00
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
CMD="python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s1.pickle b_checkpoint=models/ch2/cheetah/noret_fwd_s1/stage1_crawl/fb_stage_1_crawl.pickle tasks=crawl steps_per_stage=500000 num_evals=5 seed=1 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/cheetah/noret_o1_s1/pi1_crawl; python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s1.pickle b_checkpoint=models/ch2/cheetah/noret_fwd_s1/stage2_lf_jump/fb_stage_1_lf_jump.pickle s2_prev=models/sq/cheetah/noret_o1_s1/pi1_crawl/fb_multi.pickle tasks=lf_jump steps_per_stage=500000 num_evals=5 seed=1 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/cheetah/noret_o1_s1/pi2_lf_jump; python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s1.pickle b_checkpoint=models/ch2/cheetah/noret_fwd_s1/stage3_stand_back/fb_stage_1_stand_back.pickle s2_prev=models/sq/cheetah/noret_o1_s1/pi2_lf_jump/fb_multi.pickle tasks=stand_back steps_per_stage=500000 num_evals=5 seed=1 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/cheetah/noret_o1_s1/pi3_stand_back; python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s1.pickle b_checkpoint=models/ch2/cheetah/noret_fwd_s1/stage4_lie_on_back/fb_stage_1_lie_on_back.pickle s2_prev=models/sq/cheetah/noret_o1_s1/pi3_stand_back/fb_multi.pickle tasks=lie_on_back steps_per_stage=500000 num_evals=5 seed=1 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/cheetah/noret_o1_s1/pi4_lie_on_back"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s1.pickle b_checkpoint=models/ch2/cheetah/noret_fwd_s1/stage1_crawl/fb_stage_1_crawl.pickle tasks=crawl steps_per_stage=500000 num_evals=5 seed=1 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/cheetah/noret_o1_s1/pi1_crawl
python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s1.pickle b_checkpoint=models/ch2/cheetah/noret_fwd_s1/stage2_lf_jump/fb_stage_1_lf_jump.pickle s2_prev=models/sq/cheetah/noret_o1_s1/pi1_crawl/fb_multi.pickle tasks=lf_jump steps_per_stage=500000 num_evals=5 seed=1 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/cheetah/noret_o1_s1/pi2_lf_jump
python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s1.pickle b_checkpoint=models/ch2/cheetah/noret_fwd_s1/stage3_stand_back/fb_stage_1_stand_back.pickle s2_prev=models/sq/cheetah/noret_o1_s1/pi2_lf_jump/fb_multi.pickle tasks=stand_back steps_per_stage=500000 num_evals=5 seed=1 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/cheetah/noret_o1_s1/pi3_stand_back
python fb_onetask_tdj.py stage=2 env_name=cheetah checkpoint=saved_models/tdj/cheetah_s1.pickle b_checkpoint=models/ch2/cheetah/noret_fwd_s1/stage4_lie_on_back/fb_stage_1_lie_on_back.pickle s2_prev=models/sq/cheetah/noret_o1_s1/pi3_stand_back/fb_multi.pickle tasks=lie_on_back steps_per_stage=500000 num_evals=5 seed=1 s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/sq/cheetah/noret_o1_s1/pi4_lie_on_back
