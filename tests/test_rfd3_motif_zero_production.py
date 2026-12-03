"""Gate regressions: production stays disabled and frozen attempts cannot drift."""
import copy
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_rfd3_motif_zero_production as prod


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value)+'\n');return path

def row(i,mode):
    return {'attempt_id':str(i),'design_id':str(i),'generator':'rfd3na_unchanged','mode':mode,
        'rt_length':467,'rna_length':225,'seed':17 if mode=='joint' else 2283418521+i}

def panel():
    rows=[row(i,'joint' if i<32 else 'protein_only' if i<40 else 'rna_only') for i in range(48)]
    for i,key in enumerate([prod.ORIGINAL_ID,prod.CAPACITY_ID]):rows[i]['attempt_id']=rows[i]['design_id']=key
    dispatch={'attempts':[{'backend':'rfd3na','attempt':r,'native_input_audit':{'expected_polymers':prod.expected_polymers(r)}} for r in rows]}
    plan={'attempts':rows[:32],'monomer_attempts':rows[32:]}
    return dispatch,plan


def test_fixed48_rejects_missing_duplicate_and_mode_drift():
    dispatch,plan=panel();actual=prod.fixed_rows(dispatch,plan)
    assert len(actual)==48 and len(set(actual)-prod.REUSED_IDS)==46
    assert actual['47']['attempt']['seed']==2283418568
    for change in ['missing','duplicate','mode']:
        altered=copy.deepcopy(dispatch)
        if change=='missing':altered['attempts'].pop()
        elif change=='duplicate':altered['attempts'][-1]=altered['attempts'][0]
        else:altered['attempts'][-1]['attempt']['mode']='joint'
        with pytest.raises(ValueError):prod.fixed_rows(altered,plan)


def test_pending_blocks_before_any_source_or_capacity_work(tmp_path,monkeypatch):
    path=write(tmp_path/'pending.json',{'status':'pending_parent_production_review','production_authorized':False})
    monkeypatch.setattr(prod,'verify_source',lambda *args:pytest.fail('Must not inspect runtime before pending gate'))
    with pytest.raises(ValueError,match='disabled'):
        prod.activate(path,prod.file_sha(path),tmp_path/'missing_activation.json')


def test_activation_must_bind_exact_addendum_and_wrapper(tmp_path):
    path=write(tmp_path/'active.json',{'status':'parent_activated_production','production_authorized':True})
    activation=write(tmp_path/'activation.json',{'status':'parent_approved_production','addendum_sha256':'0'*64,'wrapper_sha256':prod.file_sha(prod.__file__)})
    with pytest.raises(ValueError,match='activation'):prod.activate(path,prod.file_sha(path),activation)


@pytest.mark.parametrize('mode,wanted,key',[('joint',{'protein':2,'rna':2},'valid_two_polymer_design'),('protein_only',{'protein':2},'valid_single_polymer_design'),('rna_only',{'rna':2},'valid_single_polymer_design')])
def test_extraction_uses_native_monomer_flag_and_correct_validity(tmp_path,monkeypatch,mode,wanted,key):
    calls=[]
    def extract(path,expected,*,monomer=False):
        calls.append((expected,monomer));return {key:True,'chains':[],'issues':[]}
    monkeypatch.setattr(prod,'extract_cif',extract)
    result=prod.parse_design(tmp_path/'native.cif',wanted,mode)
    assert result[key] and calls==[(wanted,mode!='joint')]
    with pytest.raises(ValueError):prod.parse_design(tmp_path/'native.cif',{'protein':2,'rna':2},'protein_only')


def test_reserved_draws_never_sample_or_open_other_reservations(monkeypatch):
    monkeypatch.setattr(prod,'require_reuses',lambda *a:pytest.fail('Must reject before checking any outputs'))
    for key in prod.REUSED_IDS:
        with pytest.raises(ValueError,match='registered'):prod.native_draw({},key,8)


def test_exclusive_reservation_preserves_failed_attempt(tmp_path):
    p=tmp_path/'attempt.json';prod.reserve(p,{'status':'failed_attempt_retained'})
    before=p.read_bytes()
    with pytest.raises(FileExistsError):prod.reserve(p,{'status':'reserved'})
    assert p.read_bytes()==before


def test_registration_requires_matching_durable_reservation(tmp_path,monkeypatch):
    monkeypatch.setattr(prod,'RESERVATIONS',tmp_path/'reservations');monkeypatch.setattr(prod,'OUTPUT_ROOT',tmp_path/'outputs')
    context={'rows':{key:{'output_key':str(i)} for i,key in enumerate(sorted(prod.REUSED_IDS))},
        'reused':{key:{'attempt_id':key,'execution_receipt_sha256':str(i)*64} for i,key in enumerate(sorted(prod.REUSED_IDS))},'addendum_sha256':'a'*64}
    context['rows'].update({str(i):{'output_key':'new'+str(i)} for i in range(46)})
    prod.register_reuses(context);prod.require_reuses(context)
    with pytest.raises(ValueError,match='Existing'):prod.register_reuses(context)
    p=prod.RESERVATIONS/'0.json';value=json.loads(p.read_text());value['actual_runtime_variant']='wrong';write(p,value)
    with pytest.raises(ValueError,match='registered'):prod.require_reuses(context)


def capacity_fixture(tmp_path,monkeypatch):
    source={'commit':'pinned'};checkpoint={'sha256':'pinned'};runtime={'config':{'inputs':'<bound-per-attempt>','out_dir':'<bound-per-attempt>','seed':'<bound-per-attempt>','ckpt_path':'<verified-pristine-checkpoint>'},'fabric_precision_class':'MixedPrecision','fabric_precision_value':'bf16-mixed','parameter_dtypes':{'torch.float32':1}}
    e={'status':'native_completed','exit_code':0,'adapted':False,'planned_attempt_id':prod.CAPACITY_ID,'planned_attempts_sha256':prod.PLAN_SHA,'seed':17,'steps':200,'samples':1,'mode':'joint','implementation_sha256':prod.CAPACITY_WRAPPER_SHA,'optimization_helper_sha256':prod.HELPER_SHA,'runtime_variant':prod.VARIANT,'low_memory_mode':False,'source':source,'checkpoint':checkpoint,'PYTHONHASHSEED':'17','actual_transformed_atoms':11713,'actual_fixed_sequence_atoms':0,'actual_fixed_coordinate_atoms':0,'actual_motif_positions_finite_zero':True,'dense_downstream_calls':{'process_pll':1,'project_pll':1},'instance_forward_restored':True,'peak_stats_reset':True,'slurm_job_id':'56966510','optimization_proof':{'boundary_receipt_sha256':prod.PROOF_SHA},'optimization_guard_audit':{'fast_calls':1,'fallback_calls':0,'output_shapes':[[11713,11713,16]],'output_dtypes':['torch.bfloat16'],'dense_downstream_operations_changed':False,'low_memory_mode_enabled':False,'source':source},'elapsed_seconds':112.,'peak_gpu_allocated_bytes':21e9,'peak_gpu_reserved_bytes':25e9,'gpu_total_bytes':85e9,'case':{'example':True},'prepared_manifest':{'example':True}}
    rt={'resolved_inference_config':{'inputs':'input','out_dir':'out','seed':17,'ckpt_path':'checkpoint'},'runtime_variant':prod.VARIANT,'implementation_sha256':prod.CAPACITY_WRAPPER_SHA,'optimization_helper_sha256':prod.HELPER_SHA,'optimization_proof_sha256':prod.PROOF_SHA,**{k:v for k,v in runtime.items() if k!='config'}}
    structure=tmp_path/'native.cif';structure.write_text('native fixture')
    execution=write(tmp_path/'execution.json',e)
    verification=write(tmp_path/'verification.json',{'all_expected_outputs_valid':True,'designs':[{'file':'native.cif','sha256':prod.file_sha(structure)}]})
    record=write(tmp_path/'record.json',{'attempt_id':prod.CAPACITY_ID,'planned_attempts_sha256':prod.PLAN_SHA,'valid':True,'execution_receipt_sha256':prod.file_sha(execution),'structure_sha256':prod.file_sha(structure)})
    paths={'execution':execution,'runtime':write(tmp_path/'runtime.json',rt),'verification':verification,'record':record}
    write(tmp_path/'manifest.json',{'example':True})
    monkeypatch.setattr(prod,'check_input',lambda r:(tmp_path,{'example':True},{}))
    monkeypatch.setattr(prod,'parse_design',lambda *a:{'valid_two_polymer_design':True,'chains':[]})
    return paths,e,source,checkpoint,runtime


@pytest.mark.parametrize('field,bad',[('actual_transformed_atoms',11712),('actual_fixed_sequence_atoms',1),('instance_forward_restored',False),('peak_gpu_reserved_bytes',float('nan')),('steps',50),('implementation_sha256','0'*64),('slurm_job_id','other'),('status','failed_attempt_retained'),('seed',23)])
def test_capacity_requires_real_runtime_resource_and_shape_evidence(tmp_path,monkeypatch,field,bad):
    paths,e,source,checkpoint,runtime=capacity_fixture(tmp_path,monkeypatch)
    refs={k:prod.reference(p) for k,p in paths.items()};prod.validate_capacity(refs,{},source,checkpoint,runtime)
    e[field]=bad;write(paths['execution'],e);refs['execution']=prod.reference(paths['execution'])
    with pytest.raises(ValueError):prod.validate_capacity(refs,{},source,checkpoint,runtime)


def test_finalize_monomer_does_not_require_other_polymer(tmp_path,monkeypatch):
    r=row(1,'rna_only');r['rna_length']=2
    seq='AC';digest=hashlib.sha256(seq.encode()).hexdigest()
    out=tmp_path/'draw';(out/'native').mkdir(parents=True);(out/'native/sample.cif').write_text('fixture')
    monkeypatch.setattr(prod,'extract_cif',lambda path,expected,*,monomer:{'valid_single_polymer_design':monomer,'valid_two_polymer_design':False,'chains':[{'polymer':'rna','sequence':seq,'sequence_sha256':digest,'chain':'A','residue_offset':0}]})
    e={'mode':'rna_only','expected_polymers':{'rna':2},'implementation_sha256':prod.file_sha(prod.__file__),'runtime_variant':prod.VARIANT,'optimization_addendum_sha256':'a'*64,'exit_code':0}
    write(out/'execution.json',e);record=prod.empty_record(r,'pending')
    prod.finalize_draw(out,r,e,record,{'addendum_sha256':'a'*64})
    assert record['valid'] and record['rt_sequence'] is None and record['rna_sequence']==seq
    assert json.loads((out/'design_verification.json').read_text())['all_expected_outputs_valid']


@pytest.mark.parametrize('variant,capacity',[(prod.VARIANT,None),('wrong_variant',{'execution':'present'})])
def test_active_addendum_rejects_missing_capacity_or_wrong_variant(tmp_path,variant,capacity):
    path=write(tmp_path/'active.json',{'status':'parent_activated_production','production_authorized':True,'runtime_variant':variant,'capacity':capacity})
    activation=write(tmp_path/'activation.json',{'status':'parent_approved_production','addendum_sha256':prod.file_sha(path),'wrapper_sha256':prod.file_sha(prod.__file__)})
    with pytest.raises(ValueError,match='capacity'):prod.activate(path,prod.file_sha(path),activation)


def test_actual_software_must_match_complete_capacity_dict():
    expected={'torch':'2.11.0+cu128','atomworks':'3.0.2','rc-foundry':'1.0.0','lightning':'2.6.6','biotite':'1.6.0'}
    assert prod.validate_software(dict(expected),expected)==expected
    for key in expected:
        changed=dict(expected);changed[key]='other'
        with pytest.raises(ValueError,match='software'):prod.validate_software(changed,expected)
        del changed[key]
        with pytest.raises(ValueError,match='software'):prod.validate_software(changed,expected)


def test_real_input_gate_rejects_expected_mode_and_mutated_input(tmp_path,monkeypatch):
    prepared=tmp_path/'prepared';prepared.mkdir();fixture=prepared/'parser_template.pdb';fixture.write_text('fixed test fixture')
    monkeypatch.setattr(prod,'PARSER_FIXTURE_SHA',prod.file_sha(fixture))
    # Native validate_case has its own official fixture pin; keep that declaration.
    case={'expected_polymers':{'rna':2},'kind':'synthetic_monomer','parser_fixture_sha256':prod.capacity.INPUT_SHA['parser_template.pdb'],
        'specification':{'contig':'2-2R','input':'parser_template.pdb','length':'2-2','select_fixed_atoms':False,'select_unfixed_sequence':True}}
    write(prepared/'case.json',case);write(prepared/'input.json',{'synthetic_monomer':case['specification']})
    manifest={'case_sha256':prod.file_sha(prepared/'case.json'),'input_sha256':prod.file_sha(prepared/'input.json')};write(prepared/'manifest.json',manifest)
    receipt=write(tmp_path/'receipt.json',{'status':'passed','native_polymer_residues':{'rna':2},'fixed_sequence_atoms':0,'fixed_coordinate_atoms':0,'fixture_atoms_retained':0,'prepared_manifest':manifest})
    attempt=row(1,'rna_only');attempt['rna_length']=2
    mapped={'attempt':attempt,'input_task':{'prepared':str(prepared)},'native_input_receipt':prod.reference(receipt)}
    prod.check_input(mapped)
    wrong=copy.deepcopy(mapped);wrong['attempt']['mode']='protein_only'
    with pytest.raises(ValueError,match='mode'):prod.check_input(wrong)
    write(prepared/'input.json',{'unexpected':'mutation'})
    with pytest.raises(ValueError,match='bytes'):prod.check_input(mapped)


def test_CPU_validation_context_cannot_register_or_sample():
    context={'validation_only':True}
    with pytest.raises(ValueError,match='cannot register'):prod.register_reuses(context)
    with pytest.raises(ValueError,match='cannot sample'):prod.native_draw(context,'anything',8)


def test_production_A100_threshold_is40GB_not_changed_capacity80GB():
    prod.validate_production_gpu('NVIDIA A100-SXM4-40GB',40_000_000_000)
    prod.validate_production_gpu('NVIDIA A100-SXM4-80GB',85_096_874_560)
    with pytest.raises(ValueError):prod.validate_production_gpu('NVIDIA A100',39_999_999_999)
    with pytest.raises(ValueError):prod.validate_production_gpu('NVIDIA H100',80_000_000_000)


def test_real_contextmanager_helper_provenance_unwraps_decorator():
    import retro_gan.models.rfd3_zero_mask as helper
    expected=Path(helper.__file__).resolve()
    # The prior failed gate saw contextlib.py, not the decorated implementation.
    assert Path(inspect.getsourcefile(prod.zero_mask_sinusoidal)).resolve()!=expected
    assert prod.imported_helper_source(prod.zero_mask_sinusoidal)==expected
    assert prod.file_sha(expected)==prod.HELPER_SHA
    assert prod.checked({'path':str(expected),'sha256':prod.HELPER_SHA}).resolve()==expected


def test_original_legacy_real_receipts_bind_parent_audit_without_invented_field(tmp_path):
    import shutil
    fixture=Path(__file__).parent/'fixtures/rfd3_legacy_433033'
    provenance=json.loads((fixture/'fixture_provenance.json').read_text())
    for name,entry in provenance['files'].items():
        assert prod.file_sha(fixture/name)==entry['sha256']
        shutil.copyfile(fixture/name,tmp_path/name)
    execution=json.loads((tmp_path/'execution.json').read_text())
    assert 'implementation_sha256' not in execution
    review=json.loads((tmp_path/'parent_review.json').read_text())
    original={'execution_receipt_sha256':prod.file_sha(tmp_path/'execution.json'),
        'structure_sha256':review['structure_sha256']}
    result=prod.validate_original_legacy(original,tmp_path,prod.reference(tmp_path/'parent_review.json'),execution['source'],execution['checkpoint'])
    assert result['historical_project_implementation_sha256'] is None
    for field,bad in [('execution_sha256','0'*64),('runtime_sha256','0'*64),
                      ('structure_sha256','0'*64),('successful_capacity_attempt',123),
                      ('default_dense_model_path',False)]:
        changed=copy.deepcopy(review);changed[field]=bad;write(tmp_path/'parent_review.json',changed)
        with pytest.raises(ValueError,match='Original'):
            prod.validate_original_legacy(original,tmp_path,prod.reference(tmp_path/'parent_review.json'),execution['source'],execution['checkpoint'])
    shutil.copyfile(fixture/'parent_review.json',tmp_path/'parent_review.json')
    with pytest.raises(ValueError,match='identity/budget'):
        prod.validate_original_legacy(original,tmp_path,prod.reference(tmp_path/'parent_review.json'),{'commit':'other'},execution['checkpoint'])
