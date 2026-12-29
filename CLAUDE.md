# CLFB: continual learning with Behavioral Foundation Models

Research code. A pretrained forward-backward (FB) model encodes a stream of reward tasks, one stage per task, at fixed rank, while keeping the latents of earlier tasks valid. Full method: `docs/method.md`.

## Shared context (read first)
- `docs/method.md`: method, notation, losses (short). `docs/math.md`: the full derivation, step by step, in LaTeX (same text as the Math tab of the tracker).
- `docs/decisions.md`: decisions and why. Add an entry whenever one is made.
- `docs/journal.md`: dated session notes. Add one at the end of each work session.
- `docs/experiments.md`: how runs are named, logged and reported.
- Tracker web page (progress, experiments, updates, slides): https://claude.ai/artifact/Wjzxw6x8Jk4igUg1MCNSeK . Source: `tracker/index.html`. Its data lives in the artifact database; update it with the ArtifactData tool, not by republishing the page.
- `docs/mac_setup.md`: how to work from the Mac (clone path, SSH, data not in git, launchd instead of systemd, Claude memory copy in `travel/`). The experiment queue (`queue/experiments.json`) must be driven from one machine at a time.
- A claude.ai chat project, "Continual Learning with Behavioral Foundation Models", holds earlier discussions. Claude Code cannot read it. Conclusions from it are copied into `docs/`.

## Layout
- `fb_continual.py`: single script for training and evaluation. The flags and the log format are documented in its module docstring.
- `_utils/`: `logs.py` (`parse_kwargs`), `wrappers.py` (environments).
- `saved_models/`: pretrained FB pickles (`fb_agent_classical_{cheetah,walker}.pickle`), keys `fb_params` and `actor_params`.
- `logs/<timestamp>_FBcontinual-<env>-<tasks>/`: `training_log.csv`, `eval_log.csv`, `info.txt`, a copy of the script.
- `models/<run>/`: checkpoints. `csv_files/`: exported CSVs for plotting.
- `b_reward_test.ipynb`, `plot_csv.ipynb`: analysis notebooks.
- `tracker/index.html`: source of the tracker page.
- `logs/`, `models/`, `saved_models/`, `csv_files/` and `.slurm_logs/` are gitignored.

## Running
```
python fb_continual.py env_name=walker checkpoint=saved_models/fb_agent_classical_walker.pickle tasks=walk,run
```
Flags are `key=value` (no dashes). Required: `env_name`, `checkpoint`, `tasks`. See the docstring for the rest (`lam`, `mu_b`, `mu_q`, `alpha`, `steps_per_stage`, `n_labeled`, `cross_fit`, `bc_coef`, ...).

## Environments
- Experiments run on the HPC cluster. There is a clone of this repo there; the local machine is for editing, notebooks and light checks.
- The script detects local vs cluster by whether the working directory contains `nazim`. This sets the dataset path (`../offline_qd/datasets/d4rl/` locally, `../fre_experiments/datasets/` on the cluster) and, on the cluster, `MUJOCO_GL=egl` and single-threaded BLAS.
- Stack: JAX, Flax, Optax.
- Results from the cluster do not exist locally unless copied. Do not assume the local `logs/` reflect the latest runs.

## Conventions
- Keep the script a single file with flat `key=value` flags. Match the existing style (pure helpers of the method near the top, `__main__` below).
- Do not change defaults silently: they are recorded in `info.txt` for each run and in `docs/experiments.md`.
- Log new metrics as extra CSV columns. Do not rename existing columns, because the plotting notebooks and the tracker depend on them.
- Do not commit logs, models or datasets.
- Keep notes factual: no result goes into `docs/` or the tracker without the run folder it came from.

## HPC (Jean Zay)
- Access: `ssh jz` (key based, set up in `~/.ssh/config`). Over a plain `ssh jz 'cmd'` the variable `$WORK` is empty, so run `ssh jz 'bash -l -s'` with the commands on stdin, or `ssh jz 'bash -lc "..."'`. Repo clone: `/lustre/fswork/projects/rech/vcj/uyo96iu/CLFB`.
- Notifications: `tools/hpc_status.py` sends a desktop notification (`notify-send`, grouped per job array) when jobs start, finish, fail or are cancelled; `--no-notify` and `--notify-dry` turn it off or print it.
- Seeds and run metadata: in `fb_continual.py`, `fb_pretrain.py`, `fb_critic_oracle.py` and `offline_rl_approx.py`, `seed` defaults to a random value (recorded in `info.txt`), and `info.txt` also records the Slurm job id, the git commit (flagged if tracked files were modified) and the full command (helpers `resolve_seed` and `run_info` in `_utils/logs.py`). `data_seed` and `approx_seed` still default to 0. Give an explicit `seed=` only when a run must be reproduced.
- Read-only by default. Never cancel, delete or overwrite anything on the cluster without asking.
- One-way sync of logs and code into `hpc/` (gitignored): `tools/sync_from_hpc.sh`. Nothing is ever pushed to the cluster by it.
- All sbatch files are in `scripts/` on the cluster (`a100_dev_jax_array.sh` is the main one: it runs `COMMANDS[$SLURM_ARRAY_TASK_ID]`, one array task per command; each job's `.slurm_logs/<script>_<jobid>.out` starts with `Running: <command>` and prints `LOGS_FOLDER`).
- Eval-only jobs (no training, e.g. `eval_ckpt=`) go to the V100 dev partition (easy to get): `tools/queue.py add ... --gpu v100`, chosen automatically when every command has `eval_ckpt=`. Training goes to H100: the dev partition (`qos_gpu_h100-dev`) when possible, overflow to `qos_gpu_h100-t3` (user, 2026-12-29, replaces "never H100"); `--gpu a100` still works.
- Launching an experiment: when the user asks to add one, write a new `.sh` in `scripts/` on the cluster (copy the header of `a100_dev_jax_array.sh`, set `--array` to the number of commands, put the commands in `COMMANDS`), submit it with `sbatch`, then tell the user the job id and add the experiment to the tracker with a title and a description. The user has authorized this submission step; cancelling jobs is not covered.

## Job status and tracker
- `tools/hpc_status.py --diff` (read-only, one ssh call) reads Slurm for jobs launched from `scripts/` and writes `hpc/status/jobs.json` and `hpc/status/snapshot.json`. A systemd user timer (`tools/systemd/clfb-hpc-status.{service,timer}`, every 2 minutes) runs it once installed by the user.
- The scripts cannot write to the tracker; only Claude can, through the ArtifactData tool. To refresh it ("update the tracker"), in this order:
  1. `tools/sync_from_hpc.sh` (the headline numbers are read from the local copy of the logs, so a stale copy gives stale or missing results);
  2. `tools/hpc_status.py --diff`; if it prints "changed since last push":
  3. `ArtifactData list` of the collection `snapshot` (with `out_dir` outside `.claude/`, e.g. `hpc/db_read`) for the `version`s, then `set` `snapshot/jobs` from `hpc/status/jobs_0.json` and `snapshot/curves` from `hpc/status/curves_0.json` with `if_version`; the other shards `hpc/status/jobs_<n>.json` and `hpc/status/curves_<n>.json` go to `snapshot/jobs_<n>` and `snapshot/curves_<n>` (a database document is limited to 262144 bytes and one batch request to 1 MB: send the snapshot shards in batches of 2-4 files; `hpc_status.py --diff` writes the shards at 200 kB each, the jobs shards without the fields the page never reads; the page merges all `snapshot/jobs*` and `snapshot/curves*` documents and the snapshot holds the children of multi-command jobs, not the parent);
  4. `tools/hpc_status.py --mark-pushed`.
- Tracker data: `snapshot/jobs` holds every job since 2026-10-30 (machine-written, includes `results` for finished jobs, see `tools/job_results.py`). Collection `tracking`, one doc per job id, holds what a person or Claude decides: `tracked`, `title`, `description`, `family`, `variant`, `order`, `panel`, `series` (a panel is one chart, a series one line of it). Collection `families` (title, order, description = the question, `summary` = the takeaway, `figures` = the curated charts: `plot` (eps, return, orth, fb), `panel`, `title`, `why`; written from `EXTRA` in `tools/describe_jobs.py`) defines the families of the Results tab. A Results figure always needs a one-sentence reason and labelled axes; no figure without a family `figures` entry is shown. Every family also has a `setup` paragraph (what was trained, on what, how it is evaluated), and every table figure a `legend` (`How to read this table`: what each row and group is, with the exact settings), because the page must be readable the next day without the chat. Table figures: `alltasks`, `latentcontrol`, `matrix`. `snapshot/curves` holds the learning curve of each finished job (`tools/job_results.py`). The Experiments tab lists tracked jobs for monitoring; the Results tab groups finished tracked jobs by family and variant and reports mean ± std across runs of the same variant.
- A job whose script runs several python commands in a row (`python a; python b; ...`) is split by `tools/hpc_status.py` into one child entry per command, with id `<jobId>.<i>` (i from 0, matched to the run folders in order). Tracking docs are written for the children, not for the parent (`tools/describe_jobs.py` skips it).
- New jobs are untracked by default. When the user says a job is an experiment, add its `tracking/<jobId>` doc (and for an array, every task of it): `tools/describe_jobs.py` writes title, description, family and variant from the command (add a branch there for a new kind of experiment), then push the files it writes under `hpc/status/tracking/` with an ArtifactData batch (50 writes at most per batch; `if_version` is required for documents that already exist).

## Queue of experiments (what to sbatch, and when)
- The dev QoS allows at most 10 submitted jobs per user, running plus pending, every array task counting as one (`sacctmgr` MaxSubmitPU = 10). More experiments than that wait in a local queue and are sent as slots free up. No need to group experiments in arrays: one job can run one command or several in a row.
- `queue/experiments.json` (local, git-ignored) lists the experiments in submission order; each has a script `scripts/queue/<name>.sh` (tracked, pushed, because the cluster pulls it). `tools/queue.py add|status|submit|sync|requeue` (see its docstring); `tools/queue_final.py` fills it with the experiments of the final task list.
- The user has authorized automatic submission: whenever Claude touches the cluster (a tracker refresh, a status check, a new message about experiments), run `python tools/queue.py submit` (it syncs states, counts the jobs in `squeue`, pulls the repo on the cluster, submits the queued entries that fit). It refuses to run with unpushed or uncommitted scripts: commit and push first. Never cancel or delete anything on the cluster.
- A systemd user timer (`tools/systemd/clfb-queue.{service,timer}`, every 3 minutes, runs `queue.py submit --notify`) does the same without Claude once installed by the user; a lock file (`queue/.lock`) keeps two `queue.py` from submitting at once. The in-session check that Claude schedules only lasts while the session lives.
- After new jobs start, add their tracker entries (`tools/describe_jobs.py` classifies the final-list experiments in the family `final-tasks`).
- Never run anything that evaluates or trains B(s) on the local machine; it goes to the cluster.

## Updating the shared context
At the end of a session: append to `docs/journal.md`, record any decision in `docs/decisions.md`, and add an Updates entry to the tracker. When runs finish, add Experiments rows to the tracker with the run folder name.
