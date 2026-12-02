"""Bounded native-loss retron LoRA adaptation, with fixed data and validation-only selection."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import time

from .joint_diffusion import file_sha, fresh, write_json, AA, RNA
from .joint_rfd4 import verify_release

FROZEN_PAIRS_SHA='ea2b365c9a79be5c5af4000af65de2f3d2e07ab3b259504b0398a9a14a1937ca'
FROZEN_SPLIT_SHA='5a4ab2560b7f870644f529204c304bd3edfa55cb9e70d391e110989f41b17062'
QUALITY_POLICY_SHA='9363ff8b2b2457b9f82d33c301d530f418c686ce30ac88843200f804f727e324'
SOURCE_PANEL_SHA='fe7190f739549a27d2e76e87f06e85a6e52fc1bf241c7c5c8e471d6ba180a9ae'

PROTOCOL={'rank':8,'alpha':16,'dropout':0.,'target_modules':['to_qkv','to_out_node'],
    'learning_rates':[1e-5,3e-5],'seed':17,'physical_batch':1,'effective_batch':4,
    'max_updates':200,'validation_interval':25,'patience_checks':3,'weight_decay':.01,
    'gradient_clip_norm':1.,'recycles_train_and_validation':1,
    'validation_time_grid':[.1,.2,.3,.4,.5,.6,.7,.8,.9],
    'selection':'lowest fixed-noise native joint validation loss; no transfer/test selection',
    'crop':'none; full confidence-qualified complexes'}


def validated_cases(manifest,pairs):
    index={row['pair_id']:row for row in pairs};cases=manifest['cases']
    seen=set();seen_pairs=set();groups={};splits=Counter()
    for case in cases:
        if case['case_id'] in seen or case['pair_id'] in seen_pairs:raise ValueError('Duplicate structure case or native pair')
        if Path(case['case_id']).name!=case['case_id'] or case['case_id'] in {'.','..'}:raise ValueError('Invalid case identifier')
        seen.add(case['case_id']);seen_pairs.add(case['pair_id'])
        if case.get('filter_pass') is not True:raise ValueError('Unqualified structure in training input')
        native=index[case['pair_id']]
        if case['split'] not in {'train','validation'} or native['split']!=case['split'] or native['evaluation_group']!=case['evaluation_group']:
            raise ValueError('Structure split/group disagrees with frozen sequence benchmark')
        group=case['evaluation_group']
        if group in groups and groups[group]!=case['split']:raise ValueError('Structure group crosses train/validation')
        groups[group]=case['split'];splits[case['split']]+=1
    if not splits['train'] or not splits['validation']:
        raise ValueError('Qualified training AND validation structures required; cannot select on transfer cases')
    return cases


def validate_filter_receipt(case,receipt,panel_case,policy_sha):
    if receipt.get('status')!='assessed' or receipt.get('quality_gate',{}).get('joint_quality_pass') is not True:
        raise ValueError('Structure quality receipt did not pass the frozen joint gate')
    for field,value in [('input_structure_sha256',case['structure_sha256']),('policy_sha256',policy_sha),('expected_input_sha256',panel_case['input_sha256'])]:
        if receipt.get(field)!=value:raise ValueError(f'Quality receipt {field} mismatch')
    if not isinstance(receipt.get('confidence_sha256'),str) or len(receipt['confidence_sha256'])!=64:
        raise ValueError('Missing confidence provenance')
    for field in ['pair_id','evaluation_group','split']:
        if case[field]!=panel_case[field]:raise ValueError('Qualified case differs from frozen source panel')


def structure_sequences(atoms):
    sequences={}
    for chain in sorted(set(atoms.chain_id.tolist())):
        part=atoms[atoms.chain_id==chain];seen=set();names=[]
        for resid,resname in zip(part.res_id,part.res_name):
            if int(resid) not in seen:seen.add(int(resid));names.append(str(resname))
        if names and all(n in AA for n in names):polymer='protein';sequence=''.join(AA[n] for n in names)
        elif names and all(n in RNA for n in names):polymer='rna';sequence=''.join(names)
        else:raise ValueError('Noncanonical/mixed polymer in training structure')
        if polymer in sequences:raise ValueError('Exactly one chain per polymer required')
        sequences[polymer]=sequence
    if set(sequences)!={'protein','rna'}:raise ValueError('Both molecules required')
    return sequences


def prepare(args):
    release=verify_release(args.source,args.bundle)
    import numpy as np
    import torch
    import rfproteina
    import rfproteina.conditions
    if not Path(rfproteina.__file__).resolve().is_relative_to(args.source.resolve()):raise ValueError('Imported RFD4 source mismatch')
    from atomworks.io import parse
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus
    from atomworks.io.utils.io_utils import to_cif_file
    from atomworks.ml.conditions import C_SEQ,C_CRD
    from rfproteina.utils.parse_presets import ANNOTATED_CIF
    from rfproteina.datapipes.pipeline import build_design_validation_pipeline
    from rfproteina.inference_utils.datasets import DesignProblemDataset
    from rfproteina.datapipes.collate import collate_batch
    from rfproteina.datapipes.schema.proteina import TokenType
    from .joint_rfd4_invariance import assert_free_conditions
    manifest=json.loads(args.manifest.read_text());pairs=[json.loads(x) for x in args.pairs.read_text().splitlines() if x]
    cases=validated_cases(manifest,pairs);index={row['pair_id']:row for row in pairs}
    if file_sha(args.pairs)!=FROZEN_PAIRS_SHA or file_sha(args.split_manifest)!=FROZEN_SPLIT_SHA or file_sha(args.policy)!=QUALITY_POLICY_SHA or file_sha(args.source_panel)!=SOURCE_PANEL_SHA:
        raise ValueError('Frozen pairs, partition, panel or quality-policy hash mismatch')
    splits=json.loads(args.split_manifest.read_text());panel=json.loads(args.source_panel.read_text())
    if splits['pairs_sha256']!=FROZEN_PAIRS_SHA or panel['source_pairs_sha256']!=FROZEN_PAIRS_SHA or panel['source_split_sha256']!=FROZEN_SPLIT_SHA or manifest['identity']['input_manifest_sha256']!=SOURCE_PANEL_SHA:
        raise ValueError('Transitive panel/qualified/frozen-data binding mismatch')
    panel_index={r['case_id']:r for r in panel['cases']}
    for row in pairs:
        assignment=splits['assignments'][row['pair_id']]
        if any(row[k]!=assignment[k] for k in assignment):raise ValueError('Pair metadata differs from frozen partition')
    derived_context=None
    if getattr(args,'derived_condition_manifest',None) is not None:
        from .joint_msa_provenance import load_condition,verify_qualified_case,verify_qualified_inventory,CONDITION_ID
        derived_context=load_condition(args.derived_condition_manifest,args.source_panel,args.pairs,args.split_manifest,pairs)
        if (manifest['identity'].get('derived_condition_manifest_sha256')!=derived_context['manifest_sha256']
                or manifest['identity'].get('condition_id')!=CONDITION_ID):
            raise ValueError('Qualified subset does not bind the global derived teacher condition')
        verify_qualified_inventory(derived_context,cases)
    out=fresh(args.output);records=[]
    torch.set_num_threads(args.threads)
    for case in cases:
        original=index[case['pair_id']];path=Path(case['structure_path']);filter_path=Path(case['filter_receipt_path'])
        if file_sha(path)!=case['structure_sha256'] or file_sha(filter_path)!=case['filter_receipt_sha256']:
            raise ValueError('Qualified structure/filter receipt hash mismatch')
        panel_case=panel_index[case['case_id']]
        if file_sha(args.source_panel.parent/panel_case['input_path'])!=panel_case['input_sha256']:raise ValueError('Original prediction input changed')
        filter_receipt=json.loads(filter_path.read_text());condition_provenance=None
        if derived_context is not None:
            condition_provenance=verify_qualified_case(derived_context,case,filter_receipt)
            expected_case={**panel_case,'input_sha256':condition_provenance['actual_input_sha256']}
        else:expected_case=panel_case
        validate_filter_receipt(case,filter_receipt,expected_case,QUALITY_POLICY_SHA)
        atoms=as_atom_array_plus(parse(path,config=ANNOTATED_CIF)['assemblies']['1'][0])
        sequences=structure_sequences(atoms)
        if sequences!={'protein':original['rt_sequence'],'rna':original['rna_sequence']}:
            raise ValueError('Predicted structure sequences differ from frozen native pair')
        if not np.isfinite(atoms.coord).all():raise ValueError('Nonfinite training structure coordinates')
        for condition in [C_SEQ,C_CRD]:condition.set_annotation_from_ground_truth(atoms,np.zeros(len(atoms),dtype=bool))
        assert_free_conditions(atoms)
        case_dir=out/case['case_id'];case_dir.mkdir()
        to_cif_file(atoms,str(case_dir/'input.cif'),save_standard_annotations=True,chain_disambiguation='chain_iid')
        np.random.seed(17);random.seed(17);torch.manual_seed(17)
        dataset=DesignProblemDataset(str(case_dir/'input.cif'),transform=build_design_validation_pipeline(metrics_tags=[]),num_replicates=1)
        sample=dataset[0];assert_free_conditions(sample['atom_array'])
        batch=collate_batch([sample],schema='rfproteina.datapipes.schema.proteina.ProteinaDataSample')
        batch={key:value for key,value in batch.items() if isinstance(value,torch.Tensor)}
        counts={polymer:int(((batch['token_type']==kind)&batch['padding_mask']&batch['is_resolved_mask']).sum()) for polymer,kind in [('protein',TokenType.PROTEIN),('rna',TokenType.RNA)]}
        if counts!={k:len(v) for k,v in sequences.items()}:raise ValueError('Native featurization dropped unresolved residues or either polymer')
        torch.save(batch,case_dir/'batch.pt')
        records.append({**case,'cache':str((case_dir/'batch.pt').relative_to(out)),'cache_sha256':file_sha(case_dir/'batch.pt'),
            'unconditional_input_sha256':file_sha(case_dir/'input.cif'),'supervised_tokens':counts})
        if condition_provenance is not None:records[-1]['input_condition_provenance']=condition_provenance
    receipt={'release':release,'source_manifest_sha256':file_sha(args.manifest),'pairs_sha256':file_sha(args.pairs),'split_manifest_sha256':FROZEN_SPLIT_SHA,'quality_policy_sha256':QUALITY_POLICY_SHA,'source_panel_sha256':SOURCE_PANEL_SHA,
        'protocol':PROTOCOL,'cases':records,'scope':'Native inference featurization with all conditions free; full complexes; no random crops or atomization',
        'implementation_sha256':file_sha(Path(__file__))}
    if derived_context is not None:
        from . import joint_msa_provenance
        receipt['input_condition_provenance']={'condition_id':CONDITION_ID,
            'derived_condition_manifest_sha256':derived_context['manifest_sha256'],
            'provenance_adapter_sha256':file_sha(joint_msa_provenance.__file__),
            'scope':'One globally declared TRAIN-donor MSA teacher condition; original no-MSA results retained separately.'}
    write_json(out/'manifest.json',receipt)
    print(json.dumps({'prepared_cases':len(records),'splits':dict(Counter(x['split'] for x in records))}),flush=True)


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def tensor_hash(named_tensors):
    digest=hashlib.sha256()
    for name,value in sorted(named_tensors):
        value=value.detach().cpu().contiguous()
        digest.update(name.encode());digest.update(str(value.dtype).encode());digest.update(str(tuple(value.shape)).encode())
        digest.update(value.view(-1).view(__import__('torch').uint8).numpy().tobytes())
    return digest.hexdigest()


def load_batch(prepared,case,device):
    import torch
    path=prepared/case['cache']
    if file_sha(path)!=case['cache_sha256']:raise ValueError('Prepared native feature cache changed')
    batch=torch.load(path,map_location='cpu',weights_only=True)
    return {k:v.to(device) for k,v in batch.items()}


def objective(model,batch,*,time_level=None):
    """Exact native optimized loss; frozen AE constructs clean joint targets."""
    import torch
    from rfproteina.nn.modules.pair_bias_attn import sdpa_training_context
    batch=model.preprocess_batch_for_generation(batch)
    with torch.no_grad():batch=model.add_clean_samples(batch)
    with sdpa_training_context():
        t=None if time_level is None else {mode:torch.full((1,),time_level,device=batch['padding_mask'].device) for mode in model.fm.data_modes}
        batch=model.fm.corrupt_batch(batch,**({} if t is None else {'t':t}))
        outputs=model.call_nn(batch,n_recycle=1)
        losses=model.fm.compute_loss(batch,outputs)
        optimized=model.fm.optimization_terms(losses)
        total=sum(value.mean() for value in optimized.values())
    return total,losses,batch,outputs,list(optimized)


def polymer_diagnostics(model,batch,outputs):
    from rfproteina.datapipes.schema.proteina import TokenType
    diagnostics={}
    for polymer,kind in [('protein',TokenType.PROTEIN),('rna',TokenType.RNA)]:
        restricted={**batch,'is_resolved_mask':batch['is_resolved_mask']&(batch['token_type']==kind)}
        values=model.fm.compute_fm_loss(restricted,outputs)
        diagnostics[polymer]=values
    return diagnostics


def validate(model,prepared,cases,device):
    import numpy as np
    import torch
    states=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
    prior=model.training;model.eval();rows=[]
    try:
        for case in cases:
            levels=[]
            case_seed=int(hashlib.sha256(case['case_id'].encode()).hexdigest()[:8],16)
            for j,time_level in enumerate(PROTOCOL['validation_time_grid']):
                seed=(case_seed+j)%2**32;seed_all(seed)
                batch=load_batch(prepared,case,device)
                with torch.no_grad(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                    total,losses,batch,outputs,terms=objective(model,batch,time_level=time_level)
                    diagnostic=polymer_diagnostics(model,batch,outputs)
                if not torch.isfinite(total):raise ValueError('Nonfinite validation objective')
                levels.append({'noise_time':time_level,'noise_seed':seed,'native_optimized_loss':float(total),
                    'native_loss_terms':{k:float(v.mean()) for k,v in losses.items()},
                    'optimized_terms':terms,'polymer_modality_diagnostics':{p:{k:float(v.mean()) for k,v in d.items()} for p,d in diagnostic.items()}})
            rows.append({'case_id':case['case_id'],'evaluation_group':case['evaluation_group'],
                'native_optimized_loss':sum(x['native_optimized_loss'] for x in levels)/len(levels),
                'native_loss_terms':{k:sum(x['native_loss_terms'][k] for x in levels)/len(levels) for k in levels[0]['native_loss_terms']},
                'optimized_terms':levels[0]['optimized_terms'],
                'polymer_modality_diagnostics':{p:{k:sum(x['polymer_modality_diagnostics'][p][k] for x in levels)/len(levels) for k in levels[0]['polymer_modality_diagnostics'][p]} for p in levels[0]['polymer_modality_diagnostics']},
                'noise_grid_results':levels})
    finally:
        model.train(prior);model.autoencoder.eval()
        random.setstate(states[0]);np.random.set_state(states[1]);torch.set_rng_state(states[2]);torch.cuda.set_rng_state_all(states[3])
    return {'selection_loss':sum(x['native_optimized_loss'] for x in rows)/len(rows),'cases':rows,
        'diagnostic_note':'Full nine-time noise grid for every case. Per-polymer modality losses reuse native supervised masking; separately normalized diagnostics, not extra optimization terms'}


def rng_snapshot():
    import numpy as np
    import torch
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch']);torch.cuda.set_rng_state_all(state['cuda'])


def restore_adapter_state(model,state):
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    expected=get_peft_model_state_dict(model.nn)
    if set(state)!=set(expected) or any(state[k].shape!=expected[k].shape for k in state):
        raise ValueError('Checkpoint adapter keys/shapes mismatch')
    set_peft_model_state_dict(model.nn,state)


def save_training_checkpoint(directory,state,identity):
    import torch
    directory=fresh(directory)
    torch.save(state,directory/'state.pending.pt')
    (directory/'state.pending.pt').replace(directory/'state.pt')
    write_json(directory/'receipt.json',{**identity,'state_sha256':file_sha(directory/'state.pt'),
        'update':state['update'],'implementation_sha256':file_sha(Path(__file__)),
        'contains':['current_adapter','optimizer','python_numpy_torch_cuda_rng','sampler','validation_history','selected_adapter_and_optimizer'],
        'resume_supported':True})


def train(args):
    import copy
    import importlib.metadata
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    from rfproteina.proteina import Proteina
    from rfproteina.utils.lora import add_lora_adapter,save_lora_adapter,load_lora_adapter
    release=verify_release(args.source,args.bundle)
    import rfproteina
    if not Path(rfproteina.__file__).resolve().is_relative_to(args.source.resolve()):raise ValueError('Imported RFD4 source mismatch')
    manifest=json.loads((args.prepared/'manifest.json').read_text())
    if manifest['release']!=release or manifest['protocol']!=PROTOCOL:raise ValueError('Prepared release/protocol mismatch')
    train_cases=[x for x in manifest['cases'] if x['split']=='train'];val_cases=[x for x in manifest['cases'] if x['split']=='validation']
    if not train_cases or not val_cases:raise ValueError('Qualified train and validation sets are mandatory')
    if args.lr not in PROTOCOL['learning_rates'] or args.max_updates not in range(PROTOCOL['validation_interval'],PROTOCOL['max_updates']+1,PROTOCOL['validation_interval']):
        raise ValueError('Outside the predeclared learning-rate/update budget')
    baseline=json.loads(args.baseline_execution.read_text())
    if baseline.get('adapted') is not False or baseline.get('release')!=release or baseline.get('exit_code')!=0:
        raise ValueError('Successful unchanged native RFD4 baseline receipt required before adaptation')
    if torch.cuda.device_count()!=1:raise ValueError('Exactly one allocated GPU required')
    device='cuda';out=fresh(args.output);torch.set_num_threads(args.threads)
    identity={'release':release,'prepared_manifest_sha256':file_sha(args.prepared/'manifest.json'),'baseline_execution_sha256':file_sha(args.baseline_execution),'learning_rate':args.lr,'protocol':PROTOCOL,'runtime':{k:importlib.metadata.version(k) for k in ['torch','atomworks','peft']},'gpu_name':torch.cuda.get_device_properties(0).name}
    resumed=None
    if args.resume:
        resume_receipt=json.loads(args.resume.read_text())
        if any(resume_receipt.get(k)!=v for k,v in identity.items()) or resume_receipt['implementation_sha256']!=file_sha(Path(__file__)):
            raise ValueError('Resume checkpoint source/data/protocol identity mismatch')
        state_path=args.resume.parent/'state.pt'
        if file_sha(state_path)!=resume_receipt['state_sha256']:raise ValueError('Resume state checksum mismatch')
        resumed=torch.load(state_path,map_location='cpu',weights_only=False)
        if resumed['update']>=args.max_updates:raise ValueError('Resume has already reached requested update budget')
        if resumed['bad_checks']>=PROTOCOL['patience_checks']:raise ValueError('Early-stopping budget was already exhausted; protocol forbids continuation')
    seed_all(PROTOCOL['seed']);started=time.monotonic()
    model=Proteina.from_pretrained(args.bundle,local_files_only=True,device=device,nn_overrides={'attention_type':'torch'})
    baseline_validation=resumed['baseline_validation'] if resumed else validate(model,args.prepared,val_cases,device)
    write_json(out/'unchanged_step0_validation.json',baseline_validation)
    add_lora_adapter(model,OmegaConf.create({'backend':'peft','r':8,'lora_alpha':16,'lora_dropout':0.,'train_bias':'none','target_modules':PROTOCOL['target_modules']}))
    model.train();model.autoencoder.eval()
    trainable=[p for p in model.parameters() if p.requires_grad]
    trainable_names=[name for name,p in model.named_parameters() if p.requires_grad]
    if not trainable_names or any(not name.startswith('nn.') or 'lora_' not in name for name in trainable_names):
        raise ValueError('Only shared-denoiser LoRA parameters may train')
    frozen_hash=tensor_hash((n,p) for n,p in model.named_parameters() if not p.requires_grad)
    initial_adapter_hash=tensor_hash(get_peft_model_state_dict(model.nn).items())
    initial_validation=resumed['history'][0] if resumed else validate(model,args.prepared,val_cases,device)
    max_injection_error=max(abs(a['native_optimized_loss']-b['native_optimized_loss']) for a,b in zip(baseline_validation['cases'],initial_validation['cases']))
    if max_injection_error>1e-5:raise ValueError('Zero-initialized LoRA changes step0 predictions')
    save_lora_adapter(model,out/'step0_adapter')
    optimizer=torch.optim.AdamW(trainable,lr=args.lr,weight_decay=.01)
    best_loss=initial_validation['selection_loss'];best_step=0;bad=0
    best_state={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model.nn).items()}
    best_optimizer=copy.deepcopy(optimizer.state_dict())
    history=[{'update':0,**initial_validation}];draws=[];gradient_audit=None
    rng=random.Random(PROTOCOL['seed']);order=[]
    receipt={'release':release,'implementation_sha256':file_sha(Path(__file__)),'prepared_manifest_sha256':file_sha(args.prepared/'manifest.json'),
        'unchanged_baseline_receipt_sha256':file_sha(args.baseline_execution),'protocol':PROTOCOL,'learning_rate':args.lr,
        'max_updates_this_run':args.max_updates,'capped_resource_pilot':args.max_updates<PROTOCOL['max_updates'],
        'trainable_parameters':sum(p.numel() for p in trainable),'trainable_names':trainable_names,
        'initial_frozen_parameter_sha256':frozen_hash,'initial_adapter_sha256':initial_adapter_hash,
        'zero_adapter_step0_max_loss_difference':max_injection_error,
        'software':{'python':sys.version,**{k:importlib.metadata.version(k) for k in ['torch','atomworks','peft']}},
        'gpu_name':torch.cuda.get_device_properties(0).name,'precision':'BF16 autocast/FP32 master adapter/AdamW',
        'native_objective':'fm.compute_loss + fm.optimization_terms; no added pair/self-evaluator objective',
        'frozen_sequence_head_note':'Released detached sequence readout is frozen. Its native loss is reported; shared denoiser coordinate/latent objectives supply trainable gradients.'}
    start_update=0
    if resumed:
        restore_adapter_state(model,resumed['adapter']);optimizer.load_state_dict(resumed['optimizer'])
        best_loss=resumed['best_loss'];best_step=resumed['best_step'];bad=resumed['bad_checks']
        best_state=resumed['best_adapter'];best_optimizer=resumed['best_optimizer']
        history=resumed['history'];draws=resumed['draws'];gradient_audit=resumed['gradient_audit']
        order=resumed['sampler_order'];rng.setstate(resumed['sampler_rng']);start_update=resumed['update']
        restore_rng(resumed['rng'])
        receipt['resumed_from_receipt_sha256']=file_sha(args.resume)
    def checkpoint(update):
        state={'update':update,'adapter':{k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model.nn).items()},
            'optimizer':optimizer.state_dict(),'rng':rng_snapshot(),'sampler_order':list(order),'sampler_rng':rng.getstate(),
            'best_loss':best_loss,'best_step':best_step,'bad_checks':bad,'best_adapter':best_state,'best_optimizer':best_optimizer,
            'history':history,'draws':draws,'gradient_audit':gradient_audit,'baseline_validation':baseline_validation}
        save_training_checkpoint(out/f'checkpoint-{update:04d}',state,identity)
    write_json(out/'training_started.json',receipt);checkpoint(start_update);torch.cuda.reset_peak_memory_stats()
    for update in range(start_update+1,args.max_updates+1):
        model.train();model.autoencoder.eval();optimizer.zero_grad(set_to_none=True);micro_losses=[]
        for micro in range(PROTOCOL['effective_batch']):
            if not order:order=list(range(len(train_cases)));rng.shuffle(order)
            case=train_cases[order.pop()];draws.append(case['case_id'])
            batch=load_batch(args.prepared,case,device)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                total,losses,batch,outputs,terms=objective(model,batch)
                if not torch.isfinite(total):raise ValueError('Nonfinite native training loss')
                if gradient_audit is None:
                    diagnostics=polymer_diagnostics(model,batch,outputs);gradient_audit={}
                    for polymer,values in diagnostics.items():
                        contribution=sum(v.mean() for v in values.values())
                        gradients=torch.autograd.grad(contribution,trainable,retain_graph=True,allow_unused=True)
                        norm_sq=sum(float(g.detach().float().square().sum()) for g in gradients if g is not None)
                        if not np.isfinite(norm_sq) or norm_sq<=0:raise ValueError(f'{polymer} does not contribute finite nonzero shared-adapter gradients')
                        gradient_audit[polymer]={'gradient_l2':norm_sq**.5,'native_modality_losses':{k:float(v.mean()) for k,v in values.items()},
                            'case_id':case['case_id'],'scope':'Native per-polymer supervised modality-loss gradient at first real training batch; diagnostic, not an added objective'}
                    write_json(out/'both_polymer_gradient_audit.json',gradient_audit)
                (total/PROTOCOL['effective_batch']).backward()
            micro_losses.append(float(total.detach()))
        grad_norm=float(torch.nn.utils.clip_grad_norm_(trainable,1.))
        if not np.isfinite(grad_norm):raise ValueError('Nonfinite shared adapter gradient')
        optimizer.step();optimizer.zero_grad(set_to_none=True)
        print(json.dumps({'update':update,'mean_train_loss':sum(micro_losses)/len(micro_losses),'gradient_norm':grad_norm}),flush=True)
        if update%PROTOCOL['validation_interval']==0 or update==args.max_updates:
            validation=validate(model,args.prepared,val_cases,device)
            history.append({'update':update,**validation});write_json(out/'validation_history.json',history)
            if validation['selection_loss']<best_loss:
                best_loss=validation['selection_loss'];best_step=update;bad=0
                best_state={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model.nn).items()}
                best_optimizer=copy.deepcopy(optimizer.state_dict())
            else:bad+=1
            checkpoint(update)
            if bad>=PROTOCOL['patience_checks']:break
    final_adapter_hash=tensor_hash(get_peft_model_state_dict(model.nn).items())
    if final_adapter_hash==initial_adapter_hash:raise ValueError('No adapter parameters changed despite optimizer steps')
    save_lora_adapter(model,out/'final_adapter')
    if tensor_hash((n,p) for n,p in model.named_parameters() if not p.requires_grad)!=frozen_hash:
        raise ValueError('Frozen foundation or autoencoder weights changed')
    set_peft_model_state_dict(model.nn,best_state);model.eval()
    save_lora_adapter(model,out/'selected_adapter')
    selected_hash=tensor_hash(get_peft_model_state_dict(model.nn).items())
    # Reload using the official strict adapter path onto a fresh exact base+AE pair.
    reloaded=Proteina.from_pretrained(args.bundle,local_files_only=True,device=device,nn_overrides={'attention_type':'torch'})
    load_lora_adapter(reloaded,out/'selected_adapter');reloaded.eval()
    if tensor_hash(get_peft_model_state_dict(reloaded.nn).items())!=selected_hash:raise ValueError('Strict adapter reload changed tensors')
    reload_validation=validate(reloaded,args.prepared,val_cases[:1],device)
    selected_case=next(h for h in history if h['update']==best_step)['cases'][0]
    reload_error=abs(reload_validation['cases'][0]['native_optimized_loss']-selected_case['native_optimized_loss'])
    if reload_error>1e-5:raise ValueError('Reloaded selected adapter does not reproduce fixed validation loss')
    torch.save({'optimizer_at_selected_step':best_optimizer,'selected_update':best_step},out/'selected_optimizer.pt')
    receipt.update(completed_updates=update,selected_update=best_step,selected_validation_loss=best_loss,
        final_adapter_sha256=final_adapter_hash,selected_adapter_state_sha256=selected_hash,
        selected_adapter_is_unchanged_baseline=selected_hash==initial_adapter_hash,
        selected_adapter_file_sha256=file_sha(out/'selected_adapter/adapter_model.safetensors'),
        selected_adapter_config_sha256=file_sha(out/'selected_adapter/adapter_config.json'),
        reload_validation_max_loss_difference=reload_error,elapsed_seconds=time.monotonic()-started,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        both_polymer_gradient_audit=gradient_audit,training_case_draws=draws,
        resume_supported=True,resume_scope='Periodic checkpoint receipt includes adapter, optimizer, all RNGs and sampler; selected_optimizer.pt alone is not resumable',status='completed')
    write_json(out/'validation_history.json',history)
    receipt['validation_history_sha256']=file_sha(out/'validation_history.json')
    write_json(out/'training.json',receipt)
    print(json.dumps({'completed_updates':update,'selected_update':best_step,'validation_loss':best_loss}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare')
    for field in ['source','bundle','manifest','pairs','split-manifest','source-panel','policy','output']:q.add_argument('--'+field,type=Path,required=True)
    q.add_argument('--derived-condition-manifest',type=Path)
    q.add_argument('--threads',type=int,default=2);q.set_defaults(func=prepare)
    q=sub.add_parser('train')
    for field in ['source','bundle','prepared','baseline-execution','output']:q.add_argument('--'+field,type=Path,required=True)
    q.add_argument('--lr',type=float,required=True);q.add_argument('--max-updates',type=int,default=200)
    q.add_argument('--threads',type=int,default=8);q.add_argument('--resume',type=Path);q.set_defaults(func=train)
    args=p.parse_args();args.func(args)

if __name__=='__main__':main()
