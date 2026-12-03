# Working from a Mac (travel setup)

The main machine is Linux. This page lists what to do so that a fresh clone on macOS works the same way.
Snapshot taken 2026-12-03.

## 1. Clone
```
mkdir -p ~/nazim/Script && cd ~/nazim/Script
git clone git@github.com:TheSun00000/CLFB.git && cd CLFB
```
Clone the sibling repos into the same folder, since some scripts refer to `../<repo>`. Each one has its own `MAC_SETUP.md`:
```
git clone git@github.com:TheSun00000/offline-QD.git offline_qd   # also holds datasets/d4rl used by CLFB (not in git)
git clone git@github.com:TheSun00000/IQL-FB.git
git clone git@github.com:TheSun00000/FB-QD.git
git clone git@github.com:TheSun00000/jepa_fb.git fb_jepa
git clone git@github.com:TheSun00000/jepa_fb_2.git jepa        # JEPA notes only (paper PDFs not in git)
mkdir -p url_benchmark && cp FB-QD/walker2d_modified.xml url_benchmark/   # some scripts hardcode .../url_benchmark/walker2d_modified.xml (same file as FB-QD's)
```
Background timers that are active on the Linux laptop (2026-12-03): `clfb-queue`, `clfb-hpc-status`, `fb-jepa-queue`, `oqd-hpc-sync`.

Keep `nazim` somewhere in the path. The scripts decide "local vs cluster" with `'nazim' in os.getcwd()`.
Without it, they think they are on Jean Zay: they set `MUJOCO_GL=egl` and use the cluster dataset path.
The branch `worktree-z-drift` is on GitHub too: `git worktree add .claude/worktrees/z-drift worktree-z-drift`.

The repo is **public**. Never commit SSH keys, `~/.ssh/config` or tokens to it.

## 2. SSH to Jean Zay (copy by hand, not through GitHub)
- Copy the private key(s) and `~/.ssh/config` from the Linux laptop (USB stick or AirDrop). Then `chmod 600 ~/.ssh/id_* ~/.ssh/config`.
- The config needs the `jz` block (ProxyJump through `gpu`, ControlMaster/ControlPersist 8h) and the `gpu` gateway block. Both work as-is on macOS.
- Jean Zay only accepts connections through the registered gateway (`gpu`). Abroad, reaching `gpu` may also need the university VPN.
- Test: `ssh jz 'bash -lc "echo \$WORK"'`.
- On macOS, `ssh-add --apple-use-keychain ~/.ssh/id_xxx` stores the passphrase, so the background jobs (BatchMode) can connect.

## 3. Python
Nothing trains or evaluates on the laptop (see CLAUDE.md), so there is no JAX locally.
- `tools/*.py` (queue, hpc_status, describe_jobs, job_results) use only the standard library: the system `python3` is enough.
- Notebooks: `pip install numpy pandas matplotlib seaborn scipy h5py jupyter ipykernel tqdm` (the Linux laptop has pandas 2.2, matplotlib 3.9).
- `rsync`: macOS ships an old rsync. `brew install rsync` and put `/opt/homebrew/bin` first in `PATH`. `tools/sync_from_hpc.sh` falls back to `--stats` if it can't.

## 4. Data that is not in git
| What | Where it comes from |
|---|---|
| `saved_models/*.pickle` (pretrained FB, ~95 MB) | `mkdir -p saved_models && scp 'jz:/lustre/fswork/projects/rech/vcj/uyo96iu/CLFB/saved_models/fb_agent_classical_*.pickle' saved_models/` |
| `hpc/` (cluster logs, used by the tracker refresh) | `tools/sync_from_hpc.sh` (first run pulls ~400 MB) |
| `queue/experiments.json` (local experiment queue) | `mkdir -p queue && cp travel/queue_experiments.json queue/experiments.json` |
| `logs/`, `models/`, `csv_files/` (old local runs) | Not copied. The real results are on the cluster, in `hpc/` after a sync. |
| `hpc/status/*` (snapshot pushed to the tracker) | Rebuilt by `tools/hpc_status.py --diff`. Its first run on the Mac sees every job as "changed" and pushes once; that is fine. |

## 5. The experiment queue: one machine at a time
`queue/experiments.json` is local state. If both laptops run `queue.py submit` with their own copy, the same experiment can be submitted twice.
- Before leaving, stop the timers on the Linux laptop (`systemctl --user disable --now clfb-queue.timer clfb-hpc-status.timer`), or power it off.
- When back, copy the Mac's `queue/experiments.json` back to Linux before re-enabling the timers there.
- The snapshot in `travel/queue_experiments.json` was taken 2026-12-03 (287 entries: 267 done, 12 cancelled, 7 submitted, 1 running, none waiting). `queue.py submit` re-syncs their states from Slurm on its first run.

## 6. Background timers: launchd instead of systemd
`tools/systemd/` does not work on macOS. `tools/launchd/` has the equivalents (queue every 3 min, status every 2 min):
```
REPO="$PWD"
for f in tools/launchd/*.plist; do
  sed "s#__REPO__#$REPO#" "$f" > ~/Library/LaunchAgents/$(basename "$f")
  launchctl load ~/Library/LaunchAgents/$(basename "$f")
done
# logs: /tmp/clfb-queue.log, /tmp/clfb-hpc-status.log
# stop: launchctl unload ~/Library/LaunchAgents/com.clfb.*.plist
```
They need a working non-interactive `ssh jz` (see step 2). Desktop notifications use `notify-send`, which macOS lacks. They are skipped silently; nothing breaks.

## 7. Claude Code
- `CLAUDE.md` and `docs/` come with the clone.
- Claude's auto-memory lives outside the repo; a copy is in `travel/claude_memory/`. On the Mac, the project folder name is the absolute path with every non-alphanumeric character replaced by `-`:
  ```
  D=~/.claude/projects/$(pwd | sed 's/[^a-zA-Z0-9]/-/g')/memory; mkdir -p "$D" && cp travel/claude_memory/*.md "$D"/
  ```
- The tracker (claude.ai artifact) and the ArtifactData tool are tied to the claude.ai account, not to the machine. Log in with the same account.

## 8. Other small differences
- `sed -i` takes a suffix argument on macOS (`sed -i '' ...`). The repo scripts don't use it, but one-off commands from the Linux habit may.
- `date -d` doesn't exist on macOS (BSD `date`); use `gdate` from `brew install coreutils` if a one-liner needs it.
