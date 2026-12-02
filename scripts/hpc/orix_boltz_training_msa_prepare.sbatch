#!/bin/bash
#SBATCH --job-name=retro-boltz-train-msa-prepare
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/boltz-train-msa-prepare-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source/boltz-training-msa-v1"
export TMPDIR="$ROOT/work/boltz-training-msa/tmp/$SLURM_JOB_ID"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH="$SNAPSHOT/src"
mkdir -p "$TMPDIR"
(cd "$SNAPSHOT" && echo 'b10724cb81d6af390994d1acbc8dabfc4bdb3537663d4f8110fe4655ebcf1365  SHA256SUMS' | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
PY="$ROOT/outputs/envs/boltz2-offline-v1/.pixi/envs/default/bin/python"
"$PY" "$SNAPSHOT/scripts/run_boltz_msa_calibration.py" --phase prepare \
 --cache checkpoints/boltz2 --input data/structure_reference/boltz_train_msa_calibration_v1/native_input.yaml \
 --output outputs/joint-boltz-training-msa-v1 \
 --settings "$SNAPSHOT/configs/joint_codesign/boltz_prediction_v1.json"
"$PY" - <<'PYMSA'
import hashlib,json,numpy as np
from pathlib import Path
from boltz.data.parse.a3m import parse_a3m
from boltz.data import const
root=Path('data/structure_reference/boltz_train_msa_calibration_v1')
rows=[x.strip() for x in (root/'protein.a3m').read_text().splitlines() if x and not x.startswith('>')]
seen=set();unique=[]
for row in rows:
 key=row.replace('-','').upper()
 if key not in seen:seen.add(key);unique.append(row)
native_input=json.loads((root/'native_input.yaml').read_text())
assert rows[0]==native_input['sequences'][0]['protein']['sequence']
assert len(native_input['sequences'][1]['rna']['sequence'])==133
processed=Path('outputs/joint-boltz-training-msa-v1/boltz_results_native_input/processed')
record=json.loads((processed/'manifest.json').read_text())['records'][0]
chains={c['chain_name']:c for c in record['chains']}
assert set(chains)=={'A','B'}
assert chains['A']['msa_id']=='native_input_0' and chains['A']['num_residues']==586 and chains['A']['mol_type']==0
assert chains['B']['msa_id']==-1 and chains['B']['num_residues']==133 and chains['B']['mol_type']==2
msa=parse_a3m(root/'protein.a3m',taxonomy=None,max_seqs=8192)
assert len(msa.sequences)==len(unique)
for row,seq in zip(unique,msa.sequences):
 expected=[const.token_ids[const.prot_letter_to_token[c]] for c in row if not c.islower()]
 actual=msa.residues[int(seq['res_start']):int(seq['res_end'])]
 assert len(actual)==586
 assert np.array_equal(actual,np.asarray(expected,dtype=actual.dtype))
 expected_deletions=[];count=0;position=0
 for c in row:
  if c.islower():count+=1;continue
  if count:expected_deletions.append((position,count));count=0
  position+=1
 assert count==0, 'Terminal insertion would be ignored by native parser'
 actual_deletions=msa.deletions[int(seq['del_start']):int(seq['del_end'])]
 assert np.array_equal(actual_deletions,np.asarray(expected_deletions,dtype=actual_deletions.dtype))
p=Path('outputs/joint-boltz-training-msa-v1/boltz_results_native_input/processed/msa/native_input_0.npz')
if not p.exists():
 paths=list(Path('outputs/joint-boltz-training-msa-v1/boltz_results_native_input/processed').rglob('*_0.npz'))
 paths=[x for x in paths if 'msa' in x.parts]
 assert len(paths)==1,paths
 p=paths[0]
with np.load(p,allow_pickle=False) as saved:
 for name in ('residues','deletions','sequences'):assert np.array_equal(saved[name],getattr(msa,name))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
receipt={'status':'native_protein_MSA_parser_verified','raw_A3M_rows':len(rows),'native_deduplicated_rows':len(unique),'query_columns':586,'all_native_residue_tokens_match_A3M':True,'processed_MSA_matches_direct_native_parser':True,'A3M_sha256':sha(root/'protein.a3m'),'processed_MSA_path':str(p),'processed_MSA_sha256':sha(p),'prediction_performed':False,'protein_chain_native_MSA_id':chains['A']['msa_id'],'RNA_chain_native_MSA_id':chains['B']['msa_id'],'all_insertion_deletion_features_match_A3M':True,'native_deletion_records':len(msa.deletions)}
Path('outputs/joint-boltz-training-msa-v1/native_msa_gate.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
PYMSA
