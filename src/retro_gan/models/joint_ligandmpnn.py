"""Pinned original LigandMPNN protein redesign after RFD3; RNA is reused unchanged."""
from __future__ import annotations
import argparse
from collections import Counter
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

from .joint_diffusion import AA,RNA,file_sha,fresh,write_json,FOUNDRY_COMMIT,CHECKPOINT_URL,CHECKPOINT_BYTES,validate_case
from .joint_benchmark import CASCADE_METHOD,build_plan,digest,empty_record,audit_sequence_lengths,require_backend_resource
from .joint_cascade_policy import LIGANDMPNN_STAGE_POLICY,WEIGHT_URL

REVISION=LIGANDMPNN_STAGE_POLICY['source_revision']
WEIGHT_SHA=LIGANDMPNN_STAGE_POLICY['checkpoint_sha256']
SETTINGS={key:LIGANDMPNN_STAGE_POLICY[key] for key in ['model_type','temperature','seed','batch_size','number_of_batches','pack_side_chains']}
SETTINGS['ligand_mpnn_use_side_chain_context']=LIGANDMPNN_STAGE_POLICY['side_chain_context']
BACKBONE={'N','CA','C','O'}
RFD3_WEIGHT_SHA='e8802fbc008cb4cf5a9a04985a331fb068288bdd9a5fcc6deb0861b09699039a'


def record_sha(row):return digest(json.dumps(row,sort_keys=True,separators=(',',':')))


def validate_main_plan(plan):
    expected=build_plan(plan['protocol'])
    if any(plan[k]!=expected[k] for k in ['attempts','monomer_attempts']):raise ValueError('Deterministic plan mismatch')
    # Redesign of an existing parent is not authorization for another diffusion draw.
    require_backend_resource(plan['protocol'],'rfd3na')
    return expected


def validate_parent_identity(parent,expected,plan_sha,expected_steps=None):
    if any(parent.get(key)!=value for key,value in expected.items()):raise ValueError('Parent metadata differs from its exact planned attempt')
    if plan_sha is not None and parent.get('planned_attempts_sha256')!=plan_sha:raise ValueError('Parent belongs to another plan')
    path=Path(parent['execution_receipt_path'])
    if file_sha(path)!=parent['execution_receipt_sha256']:raise ValueError('Parent execution receipt changed')
    execution=json.loads(path.read_text());checkpoint=execution.get('checkpoint',{})
    if (execution.get('adapted') is not False or execution.get('exit_code')!=0
        or execution.get('source',{}).get('commit')!=FOUNDRY_COMMIT
        or checkpoint.get('sha256')!=RFD3_WEIGHT_SHA or checkpoint.get('source_url')!=CHECKPOINT_URL
        or checkpoint.get('bytes')!=CHECKPOINT_BYTES or execution.get('samples')!=1
        or execution.get('seed')!=parent['seed']):raise ValueError('Parent execution is not the successful pinned unchanged RFD3 attempt')
    if expected_steps is not None and execution.get('steps')!=expected_steps:raise ValueError('Parent sampling budget differs from the frozen benchmark')
    case=execution.get('case',{});validate_case(case)
    mode=parent['mode'];polymers={'protein':parent['rt_length']}
    if mode=='joint':polymers['rna']=parent['rna_length']
    if mode not in {'joint','protein_only'} or case['expected_polymers']!=polymers:
        raise ValueError('Parent execution layout differs from the planned case')
    if case['kind']!=('synthetic_joint' if mode=='joint' else 'synthetic_monomer'):
        raise ValueError('Parent execution mode differs from the planned case')
    return execution


def verify_release(source,checkpoint,receipt):
    source=source.resolve();manifest=json.loads(receipt.read_text())
    if subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()!=REVISION:
        raise ValueError('Original LigandMPNN revision mismatch')
    if subprocess.check_output(['git','-C',str(source),'status','--porcelain','--untracked-files=no'],text=True).strip():
        raise ValueError('Original LigandMPNN source has tracked modifications')
    if (manifest.get('sha256')!=WEIGHT_SHA or manifest.get('url')!=WEIGHT_URL
        or manifest.get('source_revision')!=REVISION or manifest.get('bytes')!=checkpoint.stat().st_size
        or file_sha(checkpoint)!=WEIGHT_SHA):raise ValueError('Pinned LigandMPNN checkpoint mismatch')
    return {'source_revision':REVISION,'source_repository':'https://github.com/dauparas/LigandMPNN',
        'checkpoint_sha256':WEIGHT_SHA,'checkpoint_receipt_sha256':file_sha(receipt),'license':'MIT',
        'source_files':{name:file_sha(source/name) for name in ['run.py','data_utils.py','model_utils.py','sc_utils.py','LICENSE']}}


def structure_atoms(parent,monomer):
    from retro_gan.evaluation.joint_structure import read_atoms
    path=Path(parent['structure_path'])
    if file_sha(path)!=parent['structure_sha256']:raise ValueError('Parent all-atom structure digest mismatch')
    atoms,discarded=read_atoms(path)
    if discarded:raise ValueError('Parent contains discarded hydrogen/alternate/zero-occupancy atoms; no silent repair allowed')
    protein=parent['protein_chain'];rna=None if monomer else parent['rna_chain']
    if protein==rna or set(key[0] for key in atoms)!={x for x in [protein,rna] if x is not None}:
        raise ValueError('Parent has unexpected chains')
    for chain,prefix,alphabet in [(protein,'rt',AA)]+([] if monomer else [(rna,'rna',RNA)]):
        residues={}
        for (c,pos,name),row in atoms.items():
            if c==chain:residues.setdefault(pos,{})[name]=row
        positions=sorted(residues)
        offset=parent['protein_residue_offset' if prefix=='rt' else 'rna_residue_offset']
        if positions!=list(range(offset+1,offset+1+parent[prefix+'_length'])):raise ValueError('Parent residue mapping is incomplete')
        sequence=''
        for pos in positions:
            names={r['residue'] for r in residues[pos].values()}
            if len(names)!=1 or next(iter(names)) not in alphabet:raise ValueError('Noncanonical/conflicting parent residue')
            sequence+=alphabet[next(iter(names))]
            required=BACKBONE if prefix=='rt' else {'P',"C1'","C4'","O3'"}
            if not required.issubset(residues[pos]):raise ValueError('Incomplete parent backbone')
        if sequence!=parent[prefix+'_sequence'] or digest(sequence)!=parent[prefix+'_sha256']:
            raise ValueError('Parent sequence differs from all-atom structure')
    return atoms


def scaffold_atoms(atoms,parent,sequence=None,*,native_input=False):
    """Remove original protein side chains; preserve all RNA atoms and exact coordinates."""
    protein=parent['protein_chain'];offset=parent['protein_residue_offset'];length=parent['rt_length']
    if sequence is not None and (len(sequence)!=length or set(sequence)-set(AA.values())):
        raise ValueError('Redesigned protein must be canonical and match the parent length')
    inverse={one:three for three,one in AA.items()};result={};removed=[]
    for key,row in atoms.items():
        chain,pos,atom=key
        if chain==protein:
            allowed=BACKBONE|({'OXT'} if pos==offset+length and not native_input else set())
            if atom not in allowed:removed.append(list(key));continue
            row={**row}
            if sequence is not None:row['residue']=inverse[sequence[pos-offset-1]]
        result[key]=row
    return result,removed


def write_exact_pdb(atoms,path):
    lines=[]
    for serial,((chain,pos,atom),row) in enumerate(atoms.items(),1):
        if len(chain)!=1 or not 1<=pos<=9999 or serial>99999:raise ValueError('Source mapping cannot be represented exactly in original PDB CLI')
        xyz=[float(x) for x in row['xyz']]
        if any(float(f'{x:.3f}')!=x for x in xyz):raise ValueError('Original CLI would round parent coordinates; refusing geometry change')
        if any(len(f'{x:8.3f}')!=8 for x in xyz):raise ValueError('Coordinate exceeds PDB field width')
        x,y,z=xyz
        lines.append(f'ATOM  {serial:5d} {atom:^4s} {row["residue"]:>3s} {chain}{pos:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{row["occupancy"]:6.2f}{row["bfactor"]:6.2f}          {row["element"]:>2s}  ')
    path.write_text('\n'.join(lines+['END'])+'\n')


def verify_scaffold(original,redesigned,parent,sequence):
    expected,removed=scaffold_atoms(original,parent,sequence)
    if set(expected)!=set(redesigned):raise ValueError('Redesign scaffold retained stale side chains or lost source atoms')
    mapping=[];rna_atoms=0;protein_atoms=0
    for key,row in expected.items():
        actual=redesigned[key]
        if row['residue']!=actual['residue'] or row['xyz']!=actual['xyz'] or row['element']!=actual['element']:
            raise ValueError('Redesign changed coordinates, RNA identities, or atom mapping')
        is_protein=key[0]==parent['protein_chain'];protein_atoms+=is_protein;rna_atoms+=not is_protein
        mapping.append({'chain':key[0],'source_residue':key[1],'atom':key[2],
            'original_residue_name':original[key]['residue'],'output_residue_name':row['residue'],
            'coordinates_exactly_preserved':True,'polymer':'protein' if is_protein else 'rna'})
    return {'status':'passed','protein_backbone_atoms_preserved':protein_atoms,'RNA_atoms_exactly_preserved':rna_atoms,
        'removed_original_protein_sidechain_atoms':removed,'atom_mapping':mapping,
        'scope':'Backbone-only redesigned protein scaffold plus unchanged full RNA; no designed protein sidechain coordinates'}


def native(args):
    """Run the unchanged original CLI; observe its actual parser and featurizer returns."""
    import numpy as np
    import torch
    if torch.cuda.is_available():raise ValueError('This small downstream stage is CPU-only')
    torch.set_num_threads(args.threads)
    sys.path.insert(0,str(args.source.resolve()))
    import data_utils
    if Path(data_utils.__file__).resolve()!=args.source.resolve()/'data_utils.py':raise ValueError('Imported original parser mismatch')
    from retro_gan.evaluation.joint_structure import read_atoms
    prepared=json.loads(args.input_manifest.read_text())
    input_path=Path(prepared['input_path'])
    if file_sha(input_path)!=prepared['input_sha256']:raise ValueError('Native input changed')
    input_atoms,_=read_atoms(input_path)
    expected_rna=[row for key,row in input_atoms.items() if key[0]!=prepared['protein_chain']]
    receipt={'parser_calls':0,'featurizer_calls':0,'input_sha256':prepared['input_sha256'],'atomic_context':prepared['atomic_context'],
        'software':{'python':sys.version,**{name:importlib.metadata.version(name) for name in ['torch','numpy','prody','biopython']}},'device':'cpu'}
    parse_code=data_utils.parse_PDB.__code__;feature_code=data_utils.featurize.__code__;previous=sys.getprofile()

    def observer(frame,event,value):
        if event!='return':return
        if frame.f_code is parse_code:
            if frame.f_locals['chains'] or frame.f_locals['parse_all_atoms'] or frame.f_locals['parse_atoms_with_zero_occupancy']:
                raise ValueError('Original parser restricted chains or changed the fixed parsing policy')
            parsed,_,other,icodes,_=value
            if set(parsed['chain_letters'])!={prepared['protein_chain']} or not bool(parsed['mask'].all()):
                raise ValueError('Native parser lost protein backbone or parsed unintended protein chains')
            if any(icodes):raise ValueError('Native parser introduced insertion codes')
            positions=sorted({key[1] for key in input_atoms if key[0]==prepared['protein_chain']})
            if parsed['R_idx'].cpu().tolist()!=positions:raise ValueError('Native protein residue order/mapping changed')
            expected_backbone=np.asarray([[input_atoms[(prepared['protein_chain'],pos,atom)]['xyz'] for atom in ['N','CA','C','O']] for pos in positions],dtype=np.float32)
            if not np.array_equal(parsed['X'].cpu().numpy(),expected_backbone):raise ValueError('Native protein backbone coordinates changed')
            observed=int(parsed['Y_m'].sum())
            if observed!=len(expected_rna):raise ValueError('Native parser did not receive every RNA heavy atom as atomic context')
            if expected_rna:
                if other is None or set(other.getChids())!={prepared['rna_chain']}:raise ValueError('Atomic context contains non-RNA chains')
                expected=Counter(tuple(np.asarray(r['xyz'],dtype=np.float32).tolist()) for r in expected_rna)
                actual=Counter(tuple(x) for x in parsed['Y'][parsed['Y_m'].bool()].cpu().numpy().tolist())
                if expected!=actual:raise ValueError('RNA atomic context coordinates differ from actual input')
            receipt.update(parser_calls=receipt['parser_calls']+1,RNA_context_atoms_received=observed,
                parsed_protein_residues=int(parsed['mask'].shape[0]),all_input_chains_parsed=True)
        elif frame.f_code is feature_code:
            if frame.f_locals['model_type']!='ligand_mpnn' or frame.f_locals['use_atom_context']!=prepared['atomic_context'] or frame.f_locals['number_of_ligand_atoms']!=25:
                raise ValueError('Actual native featurizer selected another model/context policy')
            if not bool(value['chain_mask'].all()) or not bool(value['mask'].all()):raise ValueError('Native model is not redesigning every intended protein residue')
            active=int(value['Y_m'].sum())
            if (prepared['atomic_context']==1 and active<=0) or (prepared['atomic_context']==0 and active!=0):
                raise ValueError('Native model atomic context mask disagrees with planned stage')
            receipt.update(featurizer_calls=receipt['featurizer_calls']+1,active_context_slots_used=active,
                all_protein_positions_redesigned=True,model_type='ligand_mpnn')
            write_json(args.audit_output,receipt)
            sys.setprofile(previous)
    command=['run.py','--model_type',SETTINGS['model_type'],'--checkpoint_ligand_mpnn',str(args.checkpoint.resolve()),
        '--pdb_path',str(input_path),'--out_folder',str(args.native_output.resolve()),'--chains_to_design',prepared['protein_chain'],
        '--temperature',str(SETTINGS['temperature']),'--seed',str(SETTINGS['seed']),'--batch_size',str(SETTINGS['batch_size']),'--number_of_batches',str(SETTINGS['number_of_batches']),
        '--ligand_mpnn_use_atom_context',str(prepared['atomic_context']),
        '--ligand_mpnn_use_side_chain_context',str(SETTINGS['ligand_mpnn_use_side_chain_context']),'--pack_side_chains',str(SETTINGS['pack_side_chains']),'--save_stats','1','--verbose','0']
    write_json(args.audit_output.with_name('original_cli_arguments.json'),command)
    try:
        sys.setprofile(observer);sys.argv=command
        runpy.run_path(str(args.source.resolve()/'run.py'),run_name='__main__')
    finally:sys.setprofile(previous)
    if receipt['parser_calls']!=1 or receipt['featurizer_calls']!=1:raise ValueError('Exactly one original parser/model input pass required')


def read_fasta(path):
    rows=[]
    for line in path.read_text().splitlines():
        if line.startswith('>'):rows.append([line[1:],''])
        elif line.strip():
            if not rows:raise ValueError('FASTA sequence before header')
            rows[-1][1]+=line.strip()
    return rows


def development_parent(path):
    execution=json.loads((path/'execution.json').read_text());verification=json.loads((path/'design_verification.json').read_text())
    if (execution.get('adapted') is not False or execution.get('exit_code')!=0 or execution.get('source',{}).get('commit')!=FOUNDRY_COMMIT
        or execution.get('case',{}).get('kind')!='synthetic_joint' or execution.get('case',{}).get('expected_polymers')!={'protein':80,'rna':40}
        or not verification.get('all_expected_outputs_valid') or len(verification.get('designs',[]))!=1):
        raise ValueError('Development pilot requires the existing successful synthetic unchanged RFD3 sample')
    design=verification['designs'][0];identifier='development_rfd3na:'+file_sha(path/'execution.json')[:16]
    parent={'design_id':identifier,'generator':'rfd3na_unchanged','mode':'joint','valid':True,
        'seed':execution['seed'],
        'structure_path':str((path/design['file']).resolve()),'structure_sha256':design['sha256'],
        'execution_receipt_path':str((path/'execution.json').resolve()),'execution_receipt_sha256':file_sha(path/'execution.json')}
    for chain in design['chains']:
        polymer=chain['polymer'];prefix='rt' if polymer=='protein' else 'rna'
        parent.update({prefix+'_sequence':chain['sequence'],prefix+'_sha256':chain['sequence_sha256'],prefix+'_length':chain['residues'],
            polymer+'_chain':chain['chain'],polymer+'_residue_offset':chain.get('residue_offset',0)})
    planned={'design_id':identifier+':ligandmpnn','attempt_id':identifier+':ligandmpnn','generator':CASCADE_METHOD,
        'condition':CASCADE_METHOD,'mode':'joint_redesign','stage':'protein_redesign','seed':17,'redesign_seed':17,
        'rt_length':80,'rna_length':40,'family_is_condition':False,'parent_attempt_id':identifier,
        'newly_generated_polymers':['protein'],'reused_polymers':['rna'],'scope':'Synthetic development cascade; not a matched benchmark or RT/binding claim'}
    return planned,parent


def run(args):
    release=verify_release(args.source,args.checkpoint,args.checkpoint_receipt)
    if args.development_run:
        if any([args.planned,args.attempt_id,args.parent_records]):raise ValueError('Development and benchmark inputs cannot be mixed')
        planned,parent=development_parent(args.development_run);plan_sha=None;parent_expected={};expected_steps=None
    else:
        if not all([args.planned,args.attempt_id,args.parent_records]):raise ValueError('Frozen plan, downstream attempt and parent records required')
        plan=json.loads(args.planned.read_text());expected=validate_main_plan(plan);plan_sha=file_sha(args.planned)
        planned=next((r for r in plan['attempts']+plan['monomer_attempts'] if r['design_id']==args.attempt_id),None)
        if planned is None or planned['generator']!=CASCADE_METHOD or planned['mode'] not in {'joint_redesign','protein_only_redesign'}:
            raise ValueError('Only predeclared downstream protein-redesign attempts may run')
        candidates=[json.loads(line) for path in args.parent_records for line in path.read_text().splitlines()]
        matches=[r for r in candidates if r['design_id']==planned['parent_attempt_id']]
        if len(matches)>1:raise ValueError('Duplicate parent attempt')
        parent=matches[0] if matches else None
        parent_expected=next(r for r in expected['attempts']+expected['monomer_attempts'] if r['design_id']==planned['parent_attempt_id'])
        expected_steps=plan['protocol']['rfd3na_sampling']['steps']
    out=fresh(args.output);record=empty_record(planned,'downstream_stage_not_completed')
    record['planned_attempts_sha256']=plan_sha
    if parent is not None:record['parent_record_sha256']=record_sha(parent)
    execution={'status':'started','stage':'protein_redesign','release':release,'settings':SETTINGS,
        'parent_attempt_id':planned['parent_attempt_id'],'parent_record_sha256':record.get('parent_record_sha256'),
        'development_only':bool(args.development_run),'reviewed_stage_policy':LIGANDMPNN_STAGE_POLICY,'implementation_sha256':file_sha(Path(__file__))}
    started=time.monotonic();write_json(out/'execution.json',execution)
    try:
        if parent is None or parent.get('valid') is not True:raise ValueError('Parent attempt missing or invalid; no replacement allowed')
        if parent['generator']!='rfd3na_unchanged':raise ValueError('Redesign parent must be the unchanged raw RFD3 attempt')
        validate_parent_identity(parent,parent_expected,plan_sha,expected_steps)
        monomer=planned['mode']=='protein_only_redesign'
        if parent['mode']!=('protein_only' if monomer else 'joint'):raise ValueError('Parent diffusion mode mismatch')
        original=structure_atoms(parent,monomer)
        # RNA was already validated against the unchanged parent structure and is not redesigned.
        # Preserve it even if PDB conversion, original CLI sampling or protein validation fails later.
        if not monomer:
            record.update(rna_sequence=parent['rna_sequence'],rna_sha256=parent['rna_sha256'],
                rna_chain=parent['rna_chain'],rna_residue_offset=parent['rna_residue_offset'],
                reused_RNA_verified_from_parent_structure=True)
        input_atoms,_=scaffold_atoms(original,parent,native_input=True)
        input_path=out/'input.pdb';write_exact_pdb(input_atoms,input_path)
        input_manifest={'input_path':str(input_path.resolve()),'input_sha256':file_sha(input_path),
            'protein_chain':parent['protein_chain'],'rna_chain':None if monomer else parent['rna_chain'],
            'atomic_context':LIGANDMPNN_STAGE_POLICY['independent_protein_atom_context' if monomer else 'joint_atom_context']}
        write_json(out/'input_manifest.json',input_manifest)
        command=[sys.executable,'-m','retro_gan.models.joint_ligandmpnn','_native','--source',str(args.source.resolve()),
            '--checkpoint',str(args.checkpoint.resolve()),'--input-manifest',str((out/'input_manifest.json').resolve()),
            '--native-output',str((out/'native').resolve()),'--audit-output',str((out/'native_parser_audit.json').resolve()),'--threads',str(args.threads)]
        execution.update(command=command,atomic_context=input_manifest['atomic_context'],
            parent_structure_path=parent['structure_path'],parent_structure_sha256=parent['structure_sha256'])
        write_json(out/'execution.json',execution)
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':str(args.threads),'OPENBLAS_NUM_THREADS':str(args.threads)}
        with (out/'native.log').open('w') as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env)
        execution['native_exit_code']=result.returncode
        if result.returncode:raise RuntimeError('Original LigandMPNN failed; native log retained')
        fasta=list((out/'native/seqs').glob('*.fa'))
        if len(fasta)!=1:raise ValueError('Expected one original native FASTA output')
        sequences=read_fasta(fasta[0])
        if len(sequences)!=2 or sequences[0][1]!=parent['rt_sequence']:raise ValueError('Original CLI input/output sequence mapping mismatch')
        sequence=sequences[1][1]
        record.update(rt_sequence=sequence,rt_sha256=digest(sequence),rna_sequence=None if monomer else parent['rna_sequence'],
            rna_sha256=None if monomer else parent['rna_sha256'])
        final_atoms,_=scaffold_atoms(original,parent,sequence)
        scaffold=out/'redesigned_backbone_only.pdb';write_exact_pdb(final_atoms,scaffold)
        from retro_gan.evaluation.joint_structure import read_atoms
        reloaded,discarded=read_atoms(scaffold)
        if discarded:raise ValueError('Redesigned scaffold lost atoms during roundtrip')
        audit=verify_scaffold(original,reloaded,parent,sequence);write_json(out/'coordinate_preservation.json',audit)
        record.update(valid=True,failure_reasons=[],rt_sequence=sequence,rt_sha256=digest(sequence),
            rna_sequence=None if monomer else parent['rna_sequence'],rna_sha256=None if monomer else parent['rna_sha256'],
            structure_path=str(scaffold.resolve()),structure_sha256=file_sha(scaffold),
            protein_chain=parent['protein_chain'],protein_residue_offset=parent['protein_residue_offset'],
            rna_chain=None if monomer else parent['rna_chain'],rna_residue_offset=None if monomer else parent['rna_residue_offset'],
            source_all_atom_structure_path=parent['structure_path'],source_all_atom_structure_sha256=parent['structure_sha256'],
            structure_scope='Redesigned protein backbone only; all RNA atoms unchanged; no designed protein sidechains',
            coordinate_preservation_receipt_sha256=file_sha(out/'coordinate_preservation.json'))
        execution['status']='completed'
    except Exception as error:
        record['failure_reasons']=['parent_or_downstream_stage_failure'];record['error']=f'{type(error).__name__}: {error}'
        execution.update(status='failed',error=record['error'])
    execution['elapsed_seconds']=time.monotonic()-started;write_json(out/'execution.json',execution)
    record['execution_receipt_path']=str((out/'execution.json').resolve());record['execution_receipt_sha256']=file_sha(out/'execution.json')
    audit_sequence_lengths(record)
    write_json(out/'attempt.json',record);(out/'output_records.jsonl').write_text(json.dumps(record,sort_keys=True)+'\n')
    write_json(out/'artifact_hashes.json',{str(path.relative_to(out)):file_sha(path) for path in out.rglob('*') if path.is_file()})
    print(json.dumps({'design_id':record['design_id'],'valid':record['valid'],'elapsed_seconds':execution['elapsed_seconds']}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('run')
    for name in ['source','checkpoint','checkpoint-receipt','output']:q.add_argument('--'+name,type=Path,required=True)
    for name in ['planned','development-run']:q.add_argument('--'+name,type=Path)
    q.add_argument('--attempt-id');q.add_argument('--parent-records',type=Path,nargs='+');q.add_argument('--threads',type=int,default=8);q.set_defaults(func=run)
    q=sub.add_parser('_native')
    for name in ['source','checkpoint','input-manifest','native-output','audit-output']:q.add_argument('--'+name,type=Path,required=True)
    q.add_argument('--threads',type=int,default=8);q.set_defaults(func=native)
    args=p.parse_args();args.func(args)

if __name__=='__main__':main()
