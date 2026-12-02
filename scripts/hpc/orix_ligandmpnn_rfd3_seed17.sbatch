#!/bin/bash
# Preparation-only until parent explicitly authorizes this single CPU redesign.
# Argument: reviewed immutable source snapshot SHA256SUMS digest.
#SBATCH --job-name=retro-rfd3-ligandmpnn
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/rfd3-ligandmpnn-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source/ligandmpnn-rfd3-seed17-v1"
SNAPSHOT_SHA=${1:?Reviewed source snapshot SHA256SUMS required}
(cd "$SNAPSHOT" && printf '%s  SHA256SUMS\n' "$SNAPSHOT_SHA" | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
RUNTIME="$ROOT/outputs/envs/ligandmpnn-cpu-v1"
PY="$RUNTIME/.pixi/envs/default/bin/python"
export PYTHONPATH="$SNAPSHOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TMPDIR="$ROOT/work/ligandmpnn-rfd3-seed17/$SLURM_JOB_ID"
export LIGAND_RUNTIME="$RUNTIME"
mkdir -p "$TMPDIR" outputs/ligandmpnn-rfd3-preparation
RUN=outputs/joint-rfd3-ligandmpnn-seed17-v1
test ! -e "$RUN"
"$PY" - <<'PYGATE'
import hashlib,importlib.metadata,json,os,sys
from pathlib import Path
from retro_gan.models import joint_ligandmpnn as stage
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
runtime=Path(os.environ['LIGAND_RUNTIME'])
assert sha(runtime/'ready-433225.json')=='ee9f3013b7c6385fae16eb6e816ef9a46799cea1e5c92ebae55e875193d55ba9'
ready=json.loads((runtime/'ready-433225.json').read_text())
for name,digest in ready['files'].items():assert sha(runtime/name)==digest,name
assert sha(runtime/'cpu-verification-433225.json')=='72b3573b61cdd9789e025b91fde36202f924af22cff6cb324081482c1f27e7da'
gate=json.loads((runtime/'cpu-verification-433225.json').read_text())
assert gate['status']=='CPU_import_and_weights_verified' and gate['python']==sys.version
for package,version in gate['packages'].items():assert importlib.metadata.version(package)==version,package
assert gate['packages']['torch']=='2.2.1+cpu' and gate['packages']['numpy']=='1.23.5'
manifest=Path('data/structure_reference/ligandmpnn_rfd3_seed17_v1/manifest.json')
assert sha(manifest)=='9b8064fdab4b0f578bdee4a567d9a09ab09505c0d657dead1dc1d6cf66cfdb54'
m=json.loads(manifest.read_text())
for key in ['plan','registered_parent_source','portable_parent','relocation','native_input_preview','source_structure','source_execution']:
 assert sha(m[key]['path'])==m[key]['sha256'],key
parent=json.loads(Path(m['portable_parent']['path']).read_text());plan=json.loads(Path(m['plan']['path']).read_text())
stage.validate_main_plan(plan)
expected=next(r for r in plan['attempts'] if r['design_id']==parent['design_id'])
stage.validate_parent_identity(parent,expected,m['plan']['sha256'],plan['protocol']['rfd3na_sampling']['steps'])
assert stage.LIGANDMPNN_STAGE_POLICY==m['stage_policy']
release=stage.verify_release(Path('outputs/tools/ligandmpnn-26ec57ac'),Path('checkpoints/joint-codesign/ligandmpnn/ligandmpnn_v_32_010_25.pt'),Path('checkpoints/joint-codesign/ligandmpnn/manifest.json'))
out=Path('outputs/ligandmpnn-rfd3-preparation')/('preflight-'+os.environ['SLURM_JOB_ID']+'.json')
out.write_text(json.dumps({'status':'passed','input_manifest_sha256':sha(manifest),'runtime_ready_sha256':sha(runtime/'ready-433225.json'),'packages':gate['packages'],'release':release,'source_parent_retained':True,'sampling_started':False},indent=2)+'\n')
PYGATE
/usr/bin/time -v -o "outputs/ligandmpnn-rfd3-preparation/time-$SLURM_JOB_ID.txt" \
 "$PY" -m retro_gan.models.joint_ligandmpnn run \
 --source outputs/tools/ligandmpnn-26ec57ac \
 --checkpoint checkpoints/joint-codesign/ligandmpnn/ligandmpnn_v_32_010_25.pt \
 --checkpoint-receipt checkpoints/joint-codesign/ligandmpnn/manifest.json \
 --planned outputs/matched-joint-final-plan-v1/planned_attempts.json \
 --attempt-id length_a3466609b01fd31f:rfd3na_ligandmpnn:joint:17 \
 --parent-records data/structure_reference/ligandmpnn_rfd3_seed17_v1/parent_record.jsonl \
 --output "$RUN" --threads 4
"$PY" - "$RUN" <<'PYCHECK'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);attempt=json.loads((root/'attempt.json').read_text());execution=json.loads((root/'execution.json').read_text())
if not attempt.get('valid') or execution.get('status')!='completed':raise SystemExit('Redesign failed; actual failure and reused RNA retained, no replacement')
assert hashlib.sha256((root/'input.pdb').read_bytes()).hexdigest()=='aa7cfb3fa40b99c0bfc8c6742700eb1ff046c2af1913b89876f617c8f42d20b7'
audit=json.loads((root/'coordinate_preservation.json').read_text())
assert audit['RNA_atoms_exactly_preserved']==2763 and audit['protein_backbone_atoms_preserved']==2340
assert attempt['rna_sha256']=='e541b783bc680a3c4df596c168d2314008733c7f6b49598811ba9269fdae9da1'
print('One predeclared protein redesign complete; all RNA and protein backbone coordinates preserved')
PYCHECK
