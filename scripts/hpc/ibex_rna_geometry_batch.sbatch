#!/bin/bash
#SBATCH --job-name=retro-rna-geometry-batch
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rna-geometry-batch-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source-audit/rna-geometry-batch-v1"
SNAPSHOT_SHA=${1:?Reviewed source snapshot SHA required}
MANIFEST_SHA=${2:?Reviewed batch manifest SHA required}
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
export PYTHONPATH="$SNAPSHOT/src:$ROOT/outputs/envs/rf3-structure-deps"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export TMPDIR="$ROOT/work/rna-geometry-batch/$SLURM_JOB_ID"
EXECUTION="$ROOT/outputs/joint-rna-geometry-batch-v1-execution"
mkdir -p "$TMPDIR"
mkdir "$EXECUTION"
/usr/bin/time -v -o "$EXECUTION/resource-time.txt" "$PY" - "$SNAPSHOT" "$SNAPSHOT_SHA" "$MANIFEST_SHA" "$EXECUTION" <<'PY'
from pathlib import Path
import datetime,hashlib,json,os,subprocess,sys,time,traceback
snapshot=Path(sys.argv[1]);execution=Path(sys.argv[4])
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt={'status':'started','job_id':os.environ['SLURM_JOB_ID'],
         'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'source_manifest_sha256':sys.argv[2],'batch_manifest_sha256':sys.argv[3],
         'resources':{'CPU':2,'memory_GiB':4,'minutes':10,'GPU':0}}
def save(): (execution/'execution.json').write_text(json.dumps(receipt,indent=2)+'\n')
save();code=1;started=time.monotonic()
try:
    assert sha(snapshot/'SHA256SUMS')==sys.argv[2]
    for line in (snapshot/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1);p=snapshot/name
        assert p.is_file() and not p.is_symlink() and sha(p)==expected,name
    for line in (snapshot/'INPUTS_SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1);p=Path(name)
        assert p.is_file() and sha(p)==expected,name
    manifest=Path('outputs/joint-rna-geometry-batch-v1-reviewed-draft/manifest.json')
    assert sha(manifest)==sys.argv[3]
    from retro_gan.evaluation import rna_geometry
    assert Path(rna_geometry.__file__).resolve()==(snapshot/'src/retro_gan/evaluation/rna_geometry.py').resolve()
    _,receipt['library']=rna_geometry.pinned_backend()
    output=Path('outputs/joint-rna-geometry-batch-v1-results')
    assert not output.exists()
    command=[sys.executable,str(snapshot/'scripts/run_rna_geometry_batch.py'),'run','--manifest',str(manifest),'--output',str(output)]
    receipt['command']=command;save()
    with (execution/'worker.log').open('x') as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
    code=result.returncode;receipt['worker_returncode']=code
    receipt['status']='worker_completed' if code==0 else 'worker_failed'
    if (output/'summary.json').exists():
        summary=json.loads((output/'summary.json').read_text())
        rows=[json.loads(line) for line in (output/'rows.jsonl').read_text().splitlines()]
        expected=json.loads(manifest.read_text())['rows']
        assert [r['id'] for r in rows]==[r['id'] for r in expected]
        assert summary['planned_rows']==summary['retained_rows']==len(rows)==318
        receipt['summary']=summary
        receipt['summary_sha256']=sha(output/'summary.json');receipt['rows_sha256']=sha(output/'rows.jsonl')
        available=[r for r in rows if r['source'] is not None]
        receipt['available_structure_rows']=len(available)
        receipt['available_rows_with_both_graphs_assessed']=sum(
            r.get('graph_status')=={'pairs':'assessed','stacking':'assessed'} for r in available)
        receipt['available_rows_not_fully_assessed']=[r['id'] for r in available
            if r.get('graph_status')!={'pairs':'assessed','stacking':'assessed'}]
        receipt['interpretation']='Process completion and graph assessment statuses are distinct; no structural-quality pass threshold.'
    elif code==0:
        raise ValueError('Worker returned success without retained-row summary')
except Exception as error:
    receipt.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc());code=1
finally:
    receipt['wall_seconds']=time.monotonic()-started;save()
raise SystemExit(code)
PY
