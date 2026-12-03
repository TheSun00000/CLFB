#!/usr/bin/env bash
# One-way pull of logs and code from the HPC into ./hpc (never pushes, never deletes).
# Needs an open connection to the `jz` host (see ~/.ssh/config); without one it exits quietly.
# Usage: tools/sync_from_hpc.sh [--dry-run]
set -u

REMOTE_HOST=jz
REMOTE_DIR=/lustre/fswork/projects/rech/vcj/uyo96iu/CLFB/
DEST="$(cd "$(dirname "$0")/.." && pwd)/hpc/"
MAX_SIZE=20m

SSH_CMD="ssh -o BatchMode=yes -o ConnectTimeout=10"

if ! $SSH_CMD "$REMOTE_HOST" true 2>/dev/null; then
    echo "sync_from_hpc: no open connection to '$REMOTE_HOST', skipped (run 'ssh $REMOTE_HOST' in a terminal)" >&2
    exit 0
fi

# macOS ships an old rsync (2.6.9) or openrsync, which lack --info: fall back to --stats there
# (better: `brew install rsync`, and put /opt/homebrew/bin first in PATH).
if rsync --info=help >/dev/null 2>&1; then INFO='--info=stats1,progress0'; else INFO='--stats'; fi

mkdir -p "$DEST"
exec rsync -a $INFO --prune-empty-dirs --max-size="$MAX_SIZE" -e "$SSH_CMD" "$@" \
    --include='/logs/' --include='/logs/*/' \
    --include='/logs/*/*.csv' --include='/logs/*/info.txt' --include='/logs/*/*.png' \
    --include='/.slurm_logs/' --include='/.slurm_logs/*.out' --include='/.slurm_logs/*.err' \
    --include='/scripts/' --include='/scripts/**' \
    --include='/_utils/' --include='/_utils/*.py' \
    --include='/*.py' --include='/*.md' --include='/*.csv' \
    --exclude='*' \
    "$REMOTE_HOST:$REMOTE_DIR" "$DEST"
