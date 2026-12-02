import json
from pathlib import Path
from collections import Counter
import pytest

from retro_gan.evaluation import generated_rna as g

MODELS=Path(__file__).resolve().parents[1]/'data/reference/rna_models'


@pytest.fixture(autouse=True)
def tiny_reviewed_tokenizer(tmp_path,monkeypatch):
    """Exercise hashing/decoding without downloading model weights for unit tests."""
    path=tmp_path/'reviewed-tokenizer.json'
    path.write_text(json.dumps({'decoder':None,'model':{'type':'BPE','vocab':{
        '<pad>':0,'</s>':1,'<unk>':2,'b':3,'j':4,'n':5,'u':6,'z':7,'bjzu':125}},
        'added_tokens':[{'id':i,'content':token,'special':True}
                        for i,token in enumerate(('<pad>','</s>','<unk>'))]}))
    monkeypatch.setitem(g.TOKENIZER_PROVENANCE,'tokenizer_json_sha256',g.file_hash(path))
    original=g.load_pinned_tokenizer
    def load(location=g.DEFAULT_TOKENIZER):
        return original(path if location==g.DEFAULT_TOKENIZER else location)
    monkeypatch.setattr(g,'load_pinned_tokenizer',load)


def sample(tokens=None, sequence='ACGU', **overrides):
    row={'sample_id':'same-id','target_pair_id':'p1','rt_sha256':g.digest('MKK'),
         'rna_family':'Ec107_like','condition':'protein','rna_sequence':sequence,
         'token_ids':[0,3,4,7,6,1] if tokens is None else tokens,
         'eos_terminated':True,'unknown_token_before_eos':False,
         'unexpected_pad_before_eos':False,'unexpected_decoder_start':False,
         'alphabet_valid':True,'valid_complete':True}
    row.update(overrides)
    return row


def run_fixture(root, rows=None, manifest=None, natives=True):
    root.mkdir()
    target={'pair_id':'p1','rt_sha256':g.digest('MKK'),'rt_sequence':'MKK','rna_family':'Ec107_like',
            'rna_sequence':'ACGU','rna_sha256':g.digest('ACGU'),'split':'test'}
    if natives:
        target['known_native_RNAs']=[{'pair_id':'p1','rna_sequence':'ACGU','rna_sha256':g.digest('ACGU')},
                                    {'pair_id':'p2','rna_sequence':'GCGU','rna_sha256':g.digest('GCGU')}]
    rows=[sample()] if rows is None else rows
    (root/'generated.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (root/'targets.jsonl').write_text(json.dumps(target)+'\n')
    (root/'training_rnas.fasta').write_text('>t1\nACGU\n')
    prepared={k:g.TOKENIZER_PROVENANCE[k] for k in ('checkpoint_revision','checkpoint_provenance_sha256')}
    prepared.update(manifest or {'hash':'fixed'})
    (root/'metrics.json').write_text(json.dumps({'condition':'protein','prepared_manifest':prepared,
        'sampling':{'candidates_per_target':len(rows)},'selection':'none_all_outputs_preserved'}))
    return root


def test_raw_token_failures_and_disagreement_are_not_repaired():
    row=sample(tokens=[0,3,2,0,1],sequence='A')
    flags=g.validate_generated(row)
    assert flags['unknown_token_before_eos'] and flags['unexpected_pad_before_eos']
    assert not flags['valid_complete']
    assert set(flags['flag_mismatches'])=={'unknown_token_before_eos','unexpected_pad_before_eos','valid_complete'}
    missing=g.validate_generated(sample(tokens=[0,3],sequence='A',eos_terminated=False,valid_complete=False))
    assert not missing['eos_terminated'] and not missing['valid_complete'] and not missing['flag_mismatches']
    assert not g.validate_generated(sample(tokens=['0']))['assessable_token_ids']


def test_prepare_keeps_failures_all_natives_and_composition_matched_controls(tmp_path):
    if not MODELS.exists():pytest.skip('pinned model files not downloaded')
    rows=[sample(),sample(tokens=[0,3],sequence='A',sample_id='unfinished',eos_terminated=False,valid_complete=False)]
    source=run_fixture(tmp_path/'source',rows)
    out=tmp_path/'out';g.prepare([('adapted',source)],MODELS,out)
    records=g.read_jsonl(out/'records.jsonl')
    assert Counter(r['kind'] for r in records)=={'generated':2,'native':2,'shuffle_generated':2,'shuffle_native':2}
    originals={(r['run'],r['source_sample_id']):r for r in records if not r['kind'].startswith('shuffle_')}
    for r in records:
        if r['kind'].startswith('shuffle_'):
            assert Counter(r['rna_sequence'])==Counter(originals[r['run'],r['source_sample_id']]['rna_sequence'])
    assert not next(r for r in records if r['kind']=='generated' and r['source_sample_id']=='unfinished')['validation']['valid_complete']
    assert json.loads((out/'prepared.json').read_text())['two_strand_z_mb']==10


def test_variants_namespace_sample_ids_and_refuse_source_mismatch(tmp_path):
    if not MODELS.exists():pytest.skip('pinned model files not downloaded')
    first=run_fixture(tmp_path/'a');second=run_fixture(tmp_path/'b')
    g.prepare([('pretrained',first),('adapted',second)],MODELS,tmp_path/'good')
    rows=g.read_jsonl(tmp_path/'good/records.jsonl')
    generated=[r for r in rows if r['kind']=='generated']
    assert len(generated)==2 and len({r['assessment_id'] for r in generated})==2
    m=json.loads((second/'metrics.json').read_text());m['prepared_manifest']['hash']='different'
    (second/'metrics.json').write_text(json.dumps(m))
    with pytest.raises(ValueError,match='contract differs'):g.prepare([('a',first),('b',second)],MODELS,tmp_path/'bad')


def test_native_checksum_and_missing_candidate_rejected(tmp_path):
    with pytest.raises(ValueError,match='checksum'):g.native_references({'known_native_RNAs':[{'pair_id':'p','rna_sequence':'ACG','rna_sha256':'bad'}]})
    source=run_fixture(tmp_path/'a')
    m=json.loads((source/'metrics.json').read_text());m['sampling']['candidates_per_target']=2
    (source/'metrics.json').write_text(json.dumps(m))
    with pytest.raises(ValueError,match='omit targets'):g.prepare([('a',source)],MODELS,tmp_path/'out')


def test_cm_coverage_strand_and_unknown_target_validation(tmp_path):
    table=tmp_path/'cm.tbl'
    table.write_text('q - CM - cm 1 80 1 80 + no 1 0.5 0 50 1e-6 ! -\n'
                     'q - CM - cm 1 80 80 1 - no 1 0.5 0 50 1e-6 ! -\n')
    hits=g.parse_cm(table,{'q':100},{'CM':100})
    assert hits[0]['strict_diagnostic'] and hits[0]['model_coverage']==.8
    assert not hits[1]['strict_diagnostic']
    with pytest.raises(ValueError,match='unknown'):g.parse_cm(table,{}, {'CM':100})
    table.write_text('q - CM - cm 1 101 1 80 + no 1 0.5 0 50 1e-6 ! -\n')
    with pytest.raises(ValueError,match='endpoint'):g.parse_cm(table,{'q':100},{'CM':100})


def test_top_local_alignment_uses_bits_and_reports_reverse_orientation(tmp_path):
    table=tmp_path/'mm.tsv'
    table.write_text('q\tt1\t1\t0.5\t0.5\t100\t100\t1\t50\t1\t50\t20\t0.01\t50\n'
                     'q\tt2\t0.9\t0.8\t0.8\t100\t100\t80\t1\t1\t80\t40\t0.001\t80\n')
    rows,best=g.parse_mmseqs(table,{'q':100,'nohit':50},{'t1':100,'t2':100})
    assert len(rows)==2 and best['q']['training_id']=='t2'
    assert best['q']['relative_orientation']=='reverse_complement'
    assert 'nohit' not in best
    with pytest.raises(ValueError,match='length mismatch'):g.parse_mmseqs(table,{'q':99},{'t1':100,'t2':100})
    table.write_text(table.read_text().replace('0.8\t0.8','0.1\t0.8'))
    with pytest.raises(ValueError,match='coverage'):g.parse_mmseqs(table,{'q':100},{'t1':100,'t2':100})


def test_no_hits_and_invalid_outputs_remain_in_summary(tmp_path):
    if not MODELS.exists():pytest.skip('pinned model files not downloaded')
    rows=[sample(),sample(sequence='',sample_id='invalid',alphabet_valid=False,valid_complete=False)]
    source=run_fixture(tmp_path/'source',rows);out=tmp_path/'out'
    g.prepare([('run',source)],MODELS,out)
    (out/'cmsearch.tbl').write_text('# no CM hits\n');(out/'mmseqs.tsv').write_text('')
    report=g.summarize(out,out/'cmsearch.tbl',out/'mmseqs.tsv')
    group=next(x for x in report['groups'] if x['kind']=='generated')
    assert group['n_records']==2 and group['n_alphabet_valid']==1 and group['n_valid_complete']==1
    records=g.read_jsonl(out/'assessed_records.jsonl')
    invalid=next(x for x in records if x['kind']=='generated' and x['source_sample_id']=='invalid')
    assert invalid['cm_status']=='unassessable_invalid_alphabet'
    assert invalid['alignment_status']=='unassessable_invalid_alphabet'
    assert next(x for x in records if x['kind']=='generated' and x['source_sample_id']=='same-id')['alignment_status']=='no_reported_hit'


def test_unknown_family_and_legacy_native_scope_remain_explicit(tmp_path):
    if not MODELS.exists():pytest.skip('pinned model files not downloaded')
    source=run_fixture(tmp_path/'source',natives=False)
    for name in ('generated.jsonl','targets.jsonl'):
        rows=g.read_jsonl(source/name)
        for row in rows:row['rna_family']=None
        g.write_jsonl(source/name,rows)
    out=tmp_path/'out';manifest=g.prepare([('run',source)],MODELS,out)
    assert manifest['native_scope_counts']=={'representative_only_legacy_format':1}
    (out/'cmsearch.tbl').write_text('');(out/'mmseqs.tsv').write_text('')
    summary=g.summarize(out,out/'cmsearch.tbl',out/'mmseqs.tsv')
    group=next(x for x in summary['groups'] if x['kind']=='generated')
    assert group['n_unknown_family']==1
    assert group['cm_expected_family_strict_rate_known_family_outputs'] is None
    assert all(x['cm_expected_family_strict'] is None for x in g.read_jsonl(out/'assessed_records.jsonl'))


def test_pinned_tokenizer_roundtrip_rejects_changed_strings_tokens_and_oov(tmp_path):
    decoder=g.load_pinned_tokenizer()
    clean=g.validate_generated(sample(tokens=[0,125,1,0]),decoder)
    assert clean['decoded_rna_sequence']=='ACGU' and clean['valid_complete']
    wrong_string=g.validate_generated(sample(sequence='AAAA'),decoder)
    assert not wrong_string['valid_complete'] and not wrong_string['sequence_matches_tokens']
    assert wrong_string['decoded_rna_sequence']=='ACGU'
    changed_tokens=g.validate_generated(sample(tokens=[0,3,4,7,3,1]),decoder)
    assert changed_tokens['decoded_rna_sequence']=='ACGA' and not changed_tokens['valid_complete']
    outside=g.validate_generated(sample(tokens=[0,1000,1]),decoder)
    assert outside['out_of_vocabulary_ids']==[1000] and not outside['valid_complete']
    assert not outside['assessable_token_ids']
    corrupt=tmp_path/'tokenizer.json';corrupt.write_bytes(Path(decoder['path']).read_bytes()+b'\n')
    with pytest.raises(ValueError,match='tokenizer checksum'):g.load_pinned_tokenizer(corrupt)


def test_token_string_mismatch_preserved_in_denominator(tmp_path):
    if not MODELS.exists():pytest.skip('pinned model files not downloaded')
    source=run_fixture(tmp_path/'source',[sample(sequence='AAAA')])
    out=tmp_path/'out';g.prepare([('run',source)],MODELS,out)
    (out/'cmsearch.tbl').write_text('');(out/'mmseqs.tsv').write_text('')
    result=g.summarize(out,out/'cmsearch.tbl',out/'mmseqs.tsv')
    group=next(x for x in result['groups'] if x['kind']=='generated')
    assert group['n_records']==1 and group['n_valid_complete']==0
    assert group['n_sequence_token_mismatch']==1
    row=next(x for x in g.read_jsonl(out/'assessed_records.jsonl') if x['kind']=='generated')
    assert row['original_record']['rna_sequence']=='AAAA'
    assert row['validation']['decoded_rna_sequence']=='ACGU'
    assert row['cm_status']=='unassessable_token_sequence_mismatch'
    assert row['alignment_status']=='unassessable_token_sequence_mismatch'
    assert group['n_cm_any_strict']==0
    prepared=json.loads((out/'prepared.json').read_text());prepared.pop('tokenizer_roundtrip_version')
    (out/'prepared.json').write_text(json.dumps(prepared))
    with pytest.raises(ValueError,match='roundtrip verification'):g.verify_prepared(out)
