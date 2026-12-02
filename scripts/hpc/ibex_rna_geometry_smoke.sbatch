#!/bin/bash
#SBATCH --job-name=retro-rna-geometry-smoke
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rna-geometry-smoke-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source-audit/rna-geometry-smoke-v1"
MANIFEST_SHA=${1:?Reviewed source manifest SHA required}
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
export PYTHONPATH="$SNAPSHOT/src:$ROOT/outputs/envs/rf3-structure-deps"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export TMPDIR="$ROOT/work/rna-geometry/$SLURM_JOB_ID"
RUN="$ROOT/outputs/software-validation/rna-geometry-smoke-v1"
mkdir -p "$TMPDIR" "$(dirname "$RUN")"
mkdir "$RUN"
/usr/bin/time -v -o "$RUN/resource-time.txt" "$PY" - "$SNAPSHOT" "$MANIFEST_SHA" "$RUN" <<'PY'
from pathlib import Path
import datetime, hashlib, importlib.metadata, json, os, subprocess, sys, time
snapshot=Path(sys.argv[1]); run=Path(sys.argv[3])
sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest=snapshot/'SHA256SUMS'
assert sha(manifest)==sys.argv[2]
for line in manifest.read_text().splitlines():
    expected,name=line.split('  ',1);path=snapshot/name
    assert path.is_file() and not path.is_symlink() and sha(path)==expected,name
plan=json.loads((snapshot/'configs/joint_codesign/rna_geometry_smoke_v1.json').read_text())
from retro_gan.evaluation import rna_geometry
assert Path(rna_geometry.__file__).resolve()==(snapshot/'src/retro_gan/evaluation/rna_geometry.py').resolve()
assert sha(rna_geometry.__file__)==plan['implementation_sha256']
_,library=rna_geometry.pinned_backend()
for case in plan['cases']:
    assert sha(case['structure'])==case['structure_sha256'],case['case_id']
receipt={'status':'running','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'job_id':os.environ['SLURM_JOB_ID'],'source_manifest_sha256':sha(manifest),
         'plan_sha256':sha(snapshot/'configs/joint_codesign/rna_geometry_smoke_v1.json'),
         'library':library,'python':sys.version,'numpy':importlib.metadata.version('numpy'),
         'biopython':importlib.metadata.version('biopython'),'cases':[]}
(run/'execution.json').write_text(json.dumps(receipt,indent=2)+'\n')
for case in plan['cases']:
    output=run/(case['case_id']+'.json')
    command=[sys.executable,'-m','retro_gan.evaluation.rna_geometry','--structure',case['structure'],
             '--rna-chain',case['rna_chain'],'--rna-residue-offset',str(case['rna_residue_offset']),
             '--output',str(output)]
    started=time.monotonic()
    with (run/(case['case_id']+'.log')).open('x') as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
    item={'case_id':case['case_id'],'command':command,'returncode':result.returncode,
          'wall_seconds':time.monotonic()-started,'structure_sha256':case['structure_sha256']}
    if output.exists():
        item['report_sha256']=sha(output)
    receipt['cases'].append(item)
    (run/'execution.json').write_text(json.dumps(receipt,indent=2)+'\n')
receipt['status']='completed' if all(c['returncode']==0 for c in receipt['cases']) else 'failed'
(run/'execution.json').write_text(json.dumps(receipt,indent=2)+'\n')
raise SystemExit(0 if receipt['status']=='completed' else 1)
PY
