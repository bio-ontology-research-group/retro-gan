#!/bin/bash
#SBATCH --job-name=retro-cascade-check
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/ligandmpnn-cascade-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source-audit/ligandmpnn-cascade-review-v2"
OVERLAY="$ROOT/outputs/envs/ligandmpnn-parser-py310-v1"
PY=/ibex/scratch/projects/c2014/rob/miniconda3/envs/esmfold_hf/bin/python
export PYTHONPATH="$OVERLAY:$SNAPSHOT/src"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TMPDIR="$ROOT/work/ligandmpnn/tmp/$SLURM_JOB_ID"
export CASCADE_SNAPSHOT="$SNAPSHOT" CASCADE_OVERLAY="$OVERLAY"
mkdir -p "$TMPDIR" outputs/software-validation
"$PY" - <<'PY'
import hashlib,importlib.metadata,importlib.util,json,os,subprocess,sys
from pathlib import Path
root=Path.cwd();snapshot=Path(os.environ['CASCADE_SNAPSHOT']);overlay=Path(os.environ['CASCADE_OVERLAY'])
report={'status':'started','environment_gate_job':56946642,'production_eligible':False}
receipt_path=root/f'outputs/software-validation/rfd3na-ligandmpnn-{os.environ["SLURM_JOB_ID"]}-gate.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
try:
 rows=subprocess.check_output(['sacct','-X','-j','56946642','-n','-P','--format=JobID,State,ExitCode'],text=True).splitlines()
 rows=[x.split('|') for x in rows if x.split('|')[0]=='56946642']
 assert len(rows)==1 and rows[0][1:3]==['COMPLETED','0:0'],rows
 hashes=json.loads((snapshot/'source_hashes.json').read_text())
 for f,h in hashes.items():assert sha(snapshot/f)==h,f
 parent=root/'outputs/joint-rfd3na-pilot-432998/design'
 for f,h in json.loads((snapshot/'parent_design_hashes.json').read_text()).items():assert sha(parent/f)==h,f
 bundle=root/'checkpoints/joint-codesign/ligandmpnn'
 for f,h in json.loads((snapshot/'upstream_manifest_hashes.json').read_text()).items():assert sha(bundle/f)==h,f
 gate_path=overlay/'cpu-verification-56946642.json';gate=json.loads(gate_path.read_text())
 assert gate['status']=='CPU_import_and_weights_verified'
 assert gate['source_revision']=='26ec57ac976ade5379920dbd43c7f97a91cf82de'
 assert gate['source_manifest_sha256']==sha(bundle/'source_manifest.json')
 assert gate['checkpoint_manifest_sha256']==sha(bundle/'manifest.json')
 assert gate['checkpoint_sha256']=='161cd264061fda9680cbb940255522ae42f2966c552d045d87913d9452a80970'
 assert gate['audit_script_sha256']==hashes['scripts/audit_ligandmpnn_install.py']
 assert gate['sequence_sampling_executed'] is False and gate['benchmark_executed'] is False
 assert gate['python']==sys.version and sys.version_info[:2]==(3,10)
 for package,version in gate['packages'].items():assert importlib.metadata.version(package)==version,package
 for package,version in {'numpy':'1.23.5','ProDy':'2.4.1','biopython':'1.79','scipy':'1.12.0','torch':'2.5.1+cu121'}.items():assert gate['packages'][package]==version,(package,gate['packages'][package])
 assert Path(gate['imported_original_run']).resolve()==(root/'outputs/tools/ligandmpnn-26ec57ac/run.py').resolve()
 assert Path(gate['prody_module']).resolve()==Path(importlib.util.find_spec('prody').origin).resolve()
 assert Path(gate['prody_module']).resolve().is_relative_to(overlay.resolve())
 assert not os.environ['CUDA_VISIBLE_DEVICES']
 report.update(status='passed',environment_gate_receipt_sha256=sha(gate_path),packages=gate['packages'],source_hashes=hashes,parent_tree_verified=True)
except BaseException as error:
 report.update(status='failed',error=f'{type(error).__name__}: {error}')
 raise
finally:receipt_path.write_text(json.dumps(report,indent=2)+'\n')
PY
RUN="outputs/software-validation/rfd3na-ligandmpnn-$SLURM_JOB_ID"
/usr/bin/time -v "$PY" -m retro_gan.models.joint_ligandmpnn run \
  --source outputs/tools/ligandmpnn-26ec57ac \
  --checkpoint checkpoints/joint-codesign/ligandmpnn/ligandmpnn_v_32_010_25.pt \
  --checkpoint-receipt checkpoints/joint-codesign/ligandmpnn/manifest.json \
  --development-run outputs/joint-rfd3na-pilot-432998/design --output "$RUN" --threads 4
"$PY" - "$RUN" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);attempt=json.loads((root/'attempt.json').read_text());execution=json.loads((root/'execution.json').read_text())
if attempt.get('valid') is not True or execution.get('status')!='completed':
 raise SystemExit('Cascade failed validation; raw attempt/native log retained even if original CLI exited zero')
print(json.dumps({'status':'validated_development_cascade','valid':True,'production_eligible':False}))
PY
