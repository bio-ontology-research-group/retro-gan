#!/bin/bash
#SBATCH --job-name=retro-cache-restore
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/joint-cache-restore-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/cache-restore/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
ARCHIVE="$ROOT/outputs/cache-transfer/432747/pixi-packages.tar.zst"
EXPECTED=$(cut -d ' ' -f 1 outputs/cache-transfer/432747/sha256.txt)
printf '%s  %s\n' "$EXPECTED" "$ARCHIVE" | sha256sum -c -
DEST="$ROOT/outputs/cache/pixi-joint-offline-432747"
mkdir "$DEST"
tar --no-same-owner -I zstd -xf "$ARCHIVE" -C "$DEST"
# UV stores absolute links into its archive cache. Relocate only links into
# our original project cache; never alter the active IBEX install/cache.
python3 - "$DEST" <<'PY'
import json,os,sys
from pathlib import Path
root=Path(sys.argv[1]);old='/mnt/data/u/hohndor/retro-gan/outputs/cache/pixi-rfd3na/'
changed=0
for base,dirs,files in os.walk(root,followlinks=False):
    for name in dirs+files:
        p=Path(base)/name
        if p.is_symlink():
            target=os.readlink(p)
            if target.startswith(old):
                new=root/target[len(old):]
                if not new.exists():raise ValueError(f'Missing cache target: {new}')
                p.unlink();p.symlink_to(new);changed+=1
receipt={'relocated_cache_links':changed,'active_install_cache_untouched':True,'cache':str(root)}
(root/'transfer-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt),flush=True)
PY
