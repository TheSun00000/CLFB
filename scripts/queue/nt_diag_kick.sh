#!/bin/bash
#SBATCH --output=.slurm_logs/%x_%j.out
#SBATCH --error=.slurm_logs/%x_%j.err
#SBATCH --time=0:30:00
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
CMD="python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_kick_l_s1/fb_stage_1_kick_l.pickle s2_prev=models/nt/walker/f25_kick_l_s1/fb_multi.pickle tasks=kick_l steps_per_stage=1000 num_evals=5 seed=1 s2_ridge=none s2_loss=fb multi_task_frac=0 lr=1e-12 eval_each_steps=0 eval_dense_until=0 eval_diag=1 model_dir=models/nt/smoke/diag_f25; python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_kick_l_s1/fb_stage_1_kick_l.pickle s2_prev=models/nt/walker/f25w_kick_l_s1/fb_multi.pickle tasks=kick_l steps_per_stage=1000 num_evals=5 seed=1 s2_ridge=none s2_loss=fb multi_task_frac=0 lr=1e-12 eval_each_steps=0 eval_dense_until=0 eval_diag=1 model_dir=models/nt/smoke/diag_f25w; python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_kick_l_s1/fb_stage_1_kick_l.pickle s2_prev=models/nt/walker/u_kick_l_s1/fb_multi.pickle tasks=kick_l steps_per_stage=1000 num_evals=5 seed=1 s2_ridge=none s2_loss=fb multi_task_frac=0 lr=1e-12 eval_each_steps=0 eval_dense_until=0 eval_diag=1 model_dir=models/nt/smoke/diag_u; python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_kick_l_s1/fb_stage_1_kick_l.pickle s2_prev=models/nt/walker/f25wf_kick_l_s1/fb_multi.pickle tasks=kick_l steps_per_stage=1000 num_evals=5 seed=1 s2_ridge=none s2_loss=fb multi_task_frac=0 lr=1e-12 eval_each_steps=0 eval_dense_until=0 eval_diag=1 model_dir=models/nt/smoke/diag_f25wf"
echo "Running: $CMD"
mkdir -p models logs
python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_kick_l_s1/fb_stage_1_kick_l.pickle s2_prev=models/nt/walker/f25_kick_l_s1/fb_multi.pickle tasks=kick_l steps_per_stage=1000 num_evals=5 seed=1 s2_ridge=none s2_loss=fb multi_task_frac=0 lr=1e-12 eval_each_steps=0 eval_dense_until=0 eval_diag=1 model_dir=models/nt/smoke/diag_f25
python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_kick_l_s1/fb_stage_1_kick_l.pickle s2_prev=models/nt/walker/f25w_kick_l_s1/fb_multi.pickle tasks=kick_l steps_per_stage=1000 num_evals=5 seed=1 s2_ridge=none s2_loss=fb multi_task_frac=0 lr=1e-12 eval_each_steps=0 eval_dense_until=0 eval_diag=1 model_dir=models/nt/smoke/diag_f25w
python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_kick_l_s1/fb_stage_1_kick_l.pickle s2_prev=models/nt/walker/u_kick_l_s1/fb_multi.pickle tasks=kick_l steps_per_stage=1000 num_evals=5 seed=1 s2_ridge=none s2_loss=fb multi_task_frac=0 lr=1e-12 eval_each_steps=0 eval_dense_until=0 eval_diag=1 model_dir=models/nt/smoke/diag_u
python fb_onetask_tdj.py stage=2 env_name=walker checkpoint=saved_models/tdj/walker_s1.pickle b_checkpoint=models/rt/walker_o1/ours1ken_kick_l_s1/fb_stage_1_kick_l.pickle s2_prev=models/nt/walker/f25wf_kick_l_s1/fb_multi.pickle tasks=kick_l steps_per_stage=1000 num_evals=5 seed=1 s2_ridge=none s2_loss=fb multi_task_frac=0 lr=1e-12 eval_each_steps=0 eval_dense_until=0 eval_diag=1 model_dir=models/nt/smoke/diag_f25wf
