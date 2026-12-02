"""Independent CPU diagnostics for generated RNA regions, never binding validation.

All outputs remain in the denominator. Local alignment is not certified global
nearest-neighbor distance; retron CM consistency is conditional on CM-selected
training regions and therefore is not independent functional evidence.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess

from retro_gan.data.candidate_pairs import file_hash, model_lengths

MM_FIELDS = ['query','target','fident','qcov','tcov','qlen','tlen','qstart','qend','tstart','tend','bits','evalue','alnlen']
TOKEN_IDS = {'pad':0, 'eos':1, 'unknown':2}
TOKENIZER_PROVENANCE = {
    'checkpoint_revision':'0d8670c0b182dde128ba734dd19abc7957479b57',
    'checkpoint_provenance_sha256':'815e83036651a45f1dcaa2dbe402a2a4bf9b138dfef2e81534ac794381608695',
    'tokenizer_json_sha256':'d303b8a792b39ec961e44785c71f245dbb477f8327f68b222f0ede51773af901',
}
DEFAULT_TOKENIZER = Path('checkpoints/rnatranslator/rna_tokenizer/tokenizer.json')


def dump(path, value):
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open('w') as handle:
        for row in rows: handle.write(json.dumps(row,sort_keys=True)+'\n')


def valid_rna(sequence):
    return isinstance(sequence,str) and bool(sequence) and not set(sequence)-set('ACGU')


def digest(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def reverse_complement(sequence):
    return sequence.translate(str.maketrans('ACGU','UGCA'))[::-1]


def searchable_rna(record):
    return record['validation']['alphabet_valid'] and (record['kind']!='generated' or
        record['validation'].get('sequence_matches_tokens',False))


def load_pinned_tokenizer(path=DEFAULT_TOKENIZER):
    """Read only the reviewed vocabulary; its null decoder joins token strings.

    BPE merges affect encoding, not decoding. The pinned JSON has no decoder
    transform, so decoding is the vocabulary strings joined with spaces after
    dropping declared special IDs, followed by RNAtranslator's RNA alphabet map.
    """
    path=Path(path)
    actual=file_hash(path)
    if actual!=TOKENIZER_PROVENANCE['tokenizer_json_sha256']:
        raise ValueError('RNA tokenizer checksum mismatch')
    data=json.loads(path.read_text())
    if data['decoder'] is not None or data['model']['type']!='BPE':
        raise ValueError('unsupported reviewed tokenizer decoder')
    vocab={identifier:token for token,identifier in data['model']['vocab'].items()}
    special={item['id']:item['content'] for item in data['added_tokens'] if item['special']}
    if special!={0:'<pad>',1:'</s>',2:'<unk>'} or len(vocab)!=len(data['model']['vocab']):
        raise ValueError('unexpected tokenizer vocabulary/special IDs')
    return {'vocab':vocab,'special_ids':set(special),'path':str(path.resolve()),'sha256':actual}


def validate_generated(record, tokenizer=None):
    """Recompute flags; discrepancies reject eligibility without repairing input."""
    tokens=record.get('token_ids')
    tokenizer=load_pinned_tokenizer() if tokenizer is None else tokenizer
    if not isinstance(tokens,list) or any(type(x) is not int or x<0 for x in tokens):
        return {'assessable_token_ids':False,'flag_mismatches':['malformed_token_ids'],
                'alphabet_valid':valid_rna(record.get('rna_sequence')),'valid_complete':False,
                'decoded_rna_sequence':None,'sequence_matches_tokens':False}
    outside=sorted(set(tokens)-set(tokenizer['vocab']))
    decoded=None
    if not outside:
        raw=' '.join(tokenizer['vocab'][i] for i in tokens if i not in tokenizer['special_ids'])
        decoded=raw.replace(' ','').translate(str.maketrans('bjzuBJZU','ACGUACGU'))
    sequence_matches=decoded is not None and decoded==record.get('rna_sequence')
    content=tokens[1:] if tokens and tokens[0]==0 else tokens
    eos=1 in content
    prefix=content[:content.index(1)] if eos else content
    flags={'eos_terminated':eos,'unknown_token_before_eos':2 in prefix,
           'unexpected_pad_before_eos':0 in prefix,
           'unexpected_decoder_start':not tokens or tokens[0]!=0,
           'alphabet_valid':valid_rna(record.get('rna_sequence'))}
    complete=flags['alphabet_valid'] and eos and not any(flags[k] for k in
        ('unknown_token_before_eos','unexpected_pad_before_eos','unexpected_decoder_start'))
    recomputed={**flags,'valid_complete':complete}
    mismatch=[key for key,value in recomputed.items() if type(record.get(key)) is not bool or record[key]!=value]
    if outside:mismatch.append('out_of_vocabulary_token_ids')
    if not sequence_matches:mismatch.append('rna_sequence_token_mismatch')
    return {**recomputed,'assessable_token_ids':not outside,'flag_mismatches':mismatch,
            'out_of_vocabulary_ids':outside,'decoded_rna_sequence':decoded,
            'sequence_matches_tokens':sequence_matches,
            'valid_complete':complete and not mismatch}


def read_training(path):
    result={}; current=None; sequence=[]
    for line in Path(path).read_text().splitlines():
        if line.startswith('>'):
            if current is not None:
                if current in result: raise ValueError('duplicate training FASTA identifier')
                result[current]=''.join(sequence)
            current=line[1:].split()[0];sequence=[]
        elif line.strip():
            if current is None: raise ValueError('training FASTA lacks header')
            sequence.append(line.strip())
    if current is not None:
        if current in result: raise ValueError('duplicate training FASTA identifier')
        result[current]=''.join(sequence)
    if not result or any(not valid_rna(s) for s in result.values()):
        raise ValueError('training references must be nonempty uppercase ACGU RNA')
    return result


def native_references(target):
    if 'known_native_RNAs' in target:
        rows=target['known_native_RNAs']; scope='all_provided_native_references'
        if not isinstance(rows,list) or not rows: raise ValueError('empty known_native_RNAs')
    else:
        rows=[{k:target[k] for k in ('pair_id','rna_sequence','rna_sha256') if k in target}]
        scope='representative_only_legacy_format'
    seen=set()
    for row in rows:
        seq=row.get('rna_sequence')
        if not isinstance(row.get('pair_id'),str) or not row['pair_id']:
            raise ValueError('missing native pair identifier')
        if not valid_rna(seq) or row.get('rna_sha256')!=digest(seq):
            raise ValueError('native RNA alphabet/checksum mismatch')
        if row.get('pair_id') in seen: raise ValueError('duplicate native pair identifier')
        seen.add(row.get('pair_id'))
    return rows,scope


def prepare(runs, models, output, seed=17, tokenizer_path=DEFAULT_TOKENIZER):
    if output.exists(): raise ValueError('assessment output already exists')
    tokenizer=load_pinned_tokenizer(tokenizer_path)
    labels=[label for label,_ in runs]
    if len(labels)!=len(set(labels)): raise ValueError('duplicate run label')
    all_rows=[]; input_receipts=[]; shared=None; native_cases={}; training=None
    for label,directory in runs:
        metrics=json.loads((directory/'metrics.json').read_text())
        for key in ('checkpoint_revision','checkpoint_provenance_sha256'):
            if metrics.get('prepared_manifest',{}).get(key)!=TOKENIZER_PROVENANCE[key]:
                raise ValueError('unreviewed checkpoint/tokenizer provenance')
        targets=read_jsonl(directory/'targets.jsonl'); generated=read_jsonl(directory/'generated.jsonl')
        if not targets:raise ValueError('no held-out target cases')
        train=read_training(directory/'training_rnas.fasta')
        expected=metrics.get('sampling',{}).get('candidates_per_target')
        if type(expected) is not int or expected<1 or metrics.get('selection')!='none_all_outputs_preserved':
            raise ValueError('generation sampling/no-selection contract missing')
        target_map={r['pair_id']:r for r in targets}
        if len(target_map)!=len(targets): raise ValueError('duplicate target pair ID')
        generated_counts=Counter(r.get('target_pair_id') for r in generated)
        if set(generated_counts)!=set(target_map) or any(n!=expected for n in generated_counts.values()):
            raise ValueError('generation outputs omit targets/candidates or contain selected extras')
        cases={}
        for target in targets:
            key=(target['rt_sha256'],target.get('rna_family'))
            if key in cases: raise ValueError('duplicate RT/family target case')
            if target.get('split') not in ('validation','test'): raise ValueError('native targets must explicitly be held out')
            if 'rt_sequence' in target and digest(target['rt_sequence'])!=target['rt_sha256']:
                raise ValueError('target RT checksum mismatch')
            natives,scope=native_references(target)
            cases[key]={'representative_pair_id':target['pair_id'],'native_scope':scope,
                        'native_sequences':sorted((r['pair_id'],r['rna_sha256']) for r in natives)}
        contract={'prepared_manifest':metrics['prepared_manifest'],
                  'training_file_sha256':file_hash(directory/'training_rnas.fasta'),
                  'targets':sorted((json.dumps(k),v) for k,v in cases.items())}
        if shared is None: shared=contract;training=train
        elif contract!=shared: raise ValueError('run prepared/training/target contract differs')
        seen=set()
        for row in generated:
            if row['sample_id'] in seen: raise ValueError('duplicate sample_id within run')
            seen.add(row['sample_id'])
            target=target_map.get(row['target_pair_id'])
            if target is None or (row['rt_sha256'],row.get('rna_family'))!=(target['rt_sha256'],target.get('rna_family')):
                raise ValueError('generated record target identity/family mismatch')
            if row.get('condition')!=metrics.get('condition'):
                raise ValueError('generation condition conflicts with run metrics')
            flags=validate_generated(row,tokenizer)
            all_rows.append({'run':label,'kind':'generated','source_sample_id':row['sample_id'],
                'target_pair_id':row['target_pair_id'],'rt_sha256':row['rt_sha256'],
                'rna_family':row.get('rna_family'),'condition':row.get('condition'),
                'rna_sequence':row.get('rna_sequence'),'validation':flags,'original_record':row})
        for target in targets:
            natives,scope=native_references(target)
            for native in natives:
                key=(target['rt_sha256'],target.get('rna_family'),native['pair_id'])
                native_cases.setdefault(key,{'run':'native','kind':'native','source_sample_id':native['pair_id'],
                    'target_pair_id':target['pair_id'],'rt_sha256':target['rt_sha256'],
                    'rna_family':target.get('rna_family'),'rna_sequence':native['rna_sequence'],
                    'native_scope':scope,'validation':{'alphabet_valid':True,'valid_complete':True,'flag_mismatches':[]}})
        input_receipts.append({'label':label,'directory':str(directory),
            'files':{name:file_hash(directory/name) for name in ('generated.jsonl','targets.jsonl','training_rnas.fasta','metrics.json')}})
    if not runs: raise ValueError('at least one generation run required')
    all_rows.extend(native_cases.values())
    # The RNG seed is tied to source identity, not run ordering or Python hash().
    controls=[]
    for row in all_rows:
        if not searchable_rna(row): continue
        identity=[seed,row['run'],row['kind'],row['source_sample_id'],row.get('rt_sha256'),row.get('rna_family')]
        rng=random.Random(int(digest(json.dumps(identity,sort_keys=True)),16))
        bases=list(row['rna_sequence']);rng.shuffle(bases);sequence=''.join(bases)
        controls.append({**{k:v for k,v in row.items() if k not in ('original_record','validation')},
            'kind':'shuffle_'+row['kind'],'rna_sequence':sequence,'control_seed':seed,
            'control_unchanged':sequence==row['rna_sequence'],
            'validation':{'alphabet_valid':True,'valid_complete':True,'flag_mismatches':[]}})
    all_rows.extend(controls)
    # Verify exactly the pinned model set against package-controlled hashes.
    pinned=json.loads((Path(__file__).parents[1]/'data/rna_model_sources.json').read_text())
    model_files=[item for item in pinned['files'] if item['path'].endswith('.cm')]
    if len(model_files)!=21: raise ValueError('expected exactly 21 pinned models')
    model_bytes=[]
    for item in model_files:
        path=models/item['path']
        if file_hash(path)!=item['sha256']: raise ValueError('CM checksum mismatch: '+item['path'])
        model_bytes.append(path.read_bytes())
    output.mkdir(parents=True)
    bundle=output/'retron_models.cm';bundle.write_bytes(b'\n'.join(model_bytes))
    lengths=model_lengths(bundle)
    if len(lengths)!=21: raise ValueError('expected 21 unique CM names')
    searchable={}; train_set=set(training.values());rc_set={reverse_complement(s) for s in train_set}
    for index,row in enumerate(all_rows):
        row['assessment_id']=f'seq_{index:08d}'
        row['expected_cm_known']=row.get('rna_family') in lengths
        seq=row['rna_sequence']
        row['exact_training_match']=seq in train_set if isinstance(seq,str) else False
        row['exact_training_reverse_complement_match']=seq in rc_set if isinstance(seq,str) else False
        if searchable_rna(row): searchable[row['assessment_id']]=seq
    write_jsonl(output/'records.jsonl',all_rows)
    for name,sequences in [('pooled.fasta',searchable),('training.fasta',training)]:
        with (output/name).open('w') as handle:
            for identifier,sequence in sequences.items():handle.write('>'+identifier+'\n'+sequence.replace('U','T')+'\n')
    bases=sum(map(len,searchable.values()));z=max(10.,2*bases/1e6)
    manifest={'input_receipts':input_receipts,'shared_contract':shared,'token_ids':TOKEN_IDS,
        'tokenizer_roundtrip_version':1,
        'tokenizer_provenance':TOKENIZER_PROVENANCE,
        'verified_tokenizer_json':{'path':tokenizer['path'],'sha256':tokenizer['sha256']},
        'n_records':len(all_rows),'n_searchable':len(searchable),'n_training':len(training),
        'native_scope_counts':dict(Counter(r.get('native_scope') for r in all_rows if r['kind']=='native')),
        'target_bases':bases,'two_strand_z_mb':z,'filter_z_mb':max(500.,z),'model_lengths':lengths,
        'model_source_commit':pinned['commit'],'model_files':model_files,'seed':seed,
        'searchable_lengths':{k:len(v) for k,v in searchable.items()},'training_lengths':{k:len(v) for k,v in training.items()},
        'files':{name:file_hash(output/name) for name in ('records.jsonl','pooled.fasta','training.fasta','retron_models.cm')},
        'interpretation':'CM structural consistency on CM-selected RNA regions, not independent binding/function proof; no generation selection'}
    dump(output/'prepared.json',manifest)
    return manifest


def finite(value):
    value=float(value)
    if not math.isfinite(value): raise ValueError('nonfinite alignment statistic')
    return value


def parse_cm(path, lengths, models):
    rows=[]
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith('#'):continue
        f=line.split(maxsplit=17)
        if len(f)<17 or f[0] not in lengths or f[2] not in models: raise ValueError('unknown/malformed CM hit')
        mf,mt,qf,qt=map(int,(f[5],f[6],f[7],f[8]))
        if not 1<=mf<=mt<=models[f[2]] or not 1<=min(qf,qt)<=max(qf,qt)<=lengths[f[0]]:
            raise ValueError('CM endpoint outside sequence/model')
        if f[9] not in ('+','-') or (qf>qt)!=(f[9]=='-' ) and qf!=qt:
            raise ValueError('CM strand/endpoint mismatch')
        if f[16] not in ('!','?'): raise ValueError('invalid inclusion marker')
        e=finite(f[15]);score=finite(f[14]);coverage=(mt-mf+1)/models[f[2]]
        gc,bias=finite(f[12]),finite(f[13])
        if not 0<=gc<=1 or f[4]!='cm':raise ValueError('invalid CM statistics/model type')
        if e<0:raise ValueError('negative E-value')
        rows.append({'assessment_id':f[0],'model':f[2],'model_from':mf,'model_to':mt,
            'model_coverage':coverage,'sequence_from':qf,'sequence_to':qt,'strand':f[9],
            'sequence_coverage':(abs(qt-qf)+1)/lengths[f[0]],
            'truncation':f[10],'included':f[16]=='!','bit_score':score,'evalue':e,
            'strict_diagnostic':f[16]=='!' and e<=1e-5 and coverage>=.8 and f[10]=='no' and f[9]=='+'})
    return rows


def parse_mmseqs(path, queries, targets, retain_rows=True):
    best={};rows=[]
    with Path(path).open() as handle:
        for f in csv.DictReader(handle,delimiter='\t',fieldnames=MM_FIELDS):
            if None in f or any(v is None for v in f.values()):raise ValueError('malformed MMseqs row')
            q,t=f['query'],f['target']
            if q not in queries or t not in targets:raise ValueError('unknown MMseqs sequence')
            qlen,tlen=int(f['qlen']),int(f['tlen'])
            if (qlen,tlen)!=(queries[q],targets[t]):raise ValueError('MMseqs length mismatch')
            qf,qt,tf,tt=[int(f[k]) for k in ('qstart','qend','tstart','tend')]
            if not 1<=min(qf,qt)<=max(qf,qt)<=qlen or not 1<=min(tf,tt)<=max(tf,tt)<=tlen:
                raise ValueError('MMseqs coordinate out of bounds')
            identity,qcov,tcov=[finite(f[k]) for k in ('fident','qcov','tcov')]
            if not all(0<=v<=1 for v in (identity,qcov,tcov)):raise ValueError('MMseqs fractions invalid')
            actual_q=(abs(qt-qf)+1)/qlen;actual_t=(abs(tt-tf)+1)/tlen
            if abs(actual_q-qcov)>.0011 or abs(actual_t-tcov)>.0011:raise ValueError('MMseqs coverage/endpoint mismatch')
            bits,e=finite(f['bits']),finite(f['evalue'])
            if e<0:raise ValueError('negative alignment E-value')
            alnlen=int(f['alnlen'])
            if alnlen<max(abs(qt-qf)+1,abs(tt-tf)+1):raise ValueError('alignment length shorter than endpoints')
            row={'assessment_id':q,'training_id':t,'identity':identity,'query_coverage':actual_q,
                 'training_coverage':actual_t,'bit_score':bits,'evalue':e,'alignment_length':alnlen,
                 'query_from':qf,'query_to':qt,'training_from':tf,'training_to':tt,
                 'relative_orientation':'reverse_complement' if (qt-qf)*(tt-tf)<0 else 'same',
                 'interpretation':'best reported local alignment by bit score; not certified globally nearest sequence'}
            if retain_rows:rows.append(row)
            key=(-bits,e,-min(actual_q,actual_t),t)
            if q not in best or key<best[q][0]:best[q]=(key,row)
    return rows,{q:item[1] for q,item in best.items()}


def verify_prepared(directory):
    manifest=json.loads((directory/'prepared.json').read_text())
    if (manifest.get('tokenizer_roundtrip_version')!=1 or
        manifest.get('verified_tokenizer_json',{}).get('sha256')!=TOKENIZER_PROVENANCE['tokenizer_json_sha256']):
        raise ValueError('prepared assessment lacks pinned tokenizer roundtrip verification; prepare fresh inputs')
    for name,expected in manifest['files'].items():
        if file_hash(directory/name)!=expected:raise ValueError('prepared assessment input changed: '+name)
    return manifest


def summarize(directory, cm_table, mm_table):
    manifest=verify_prepared(directory);records=read_jsonl(directory/'records.jsonl')
    cm=parse_cm(cm_table,manifest['searchable_lengths'],manifest['model_lengths'])
    _,best=parse_mmseqs(mm_table,manifest['searchable_lengths'],manifest['training_lengths'],retain_rows=False)
    by_query=defaultdict(list)
    for hit in cm:by_query[hit['assessment_id']].append(hit)
    aggregates={}
    for record in records:
        identifier=record['assessment_id'];searchable=identifier in manifest['searchable_lengths']
        hits=by_query[identifier]
        unassessable=('unassessable_invalid_alphabet' if not record['validation']['alphabet_valid']
                     else 'unassessable_token_sequence_mismatch')
        record['alignment_status']='reported_local_hit' if identifier in best else ('no_reported_hit' if searchable else unassessable)
        record['top_training_local_alignment']=best.get(identifier)
        record['cm_status']='reported_hits' if hits else ('no_reported_hits' if searchable else unassessable)
        record['cm_any_included']=any(h['included'] for h in hits)
        record['cm_any_strict']=any(h['strict_diagnostic'] for h in hits)
        record['cm_expected_family_strict']=(any(h['strict_diagnostic'] and h['model']==record.get('rna_family') for h in hits)
            if record['expected_cm_known'] else None)
        key=(record['run'],record['kind'],record.get('rna_family'))
        if key not in aggregates:
            aggregates[key]={'run':key[0],'kind':key[1],'rna_family':key[2],'n_records':0,
                'n_alphabet_valid':0,'n_valid_complete':0,'n_eos_terminated':0,'n_flag_mismatch':0,
                'n_unknown_token_before_eos':0,'n_unexpected_pad_before_eos':0,'n_unexpected_decoder_start':0,
                'n_sequence_token_mismatch':0,'n_out_of_vocabulary':0,
                'n_exact_training_match':0,'n_exact_training_reverse_complement_match':0,
                'n_reported_alignment':0,'n_cm_any_included':0,'n_cm_any_strict':0,
                'n_cm_expected_family_strict':0,'n_unknown_family':0,
                'n_complete_cm_any_strict':0,'n_complete_cm_expected_family_strict':0}
        a=aggregates[key];a['n_records']+=1
        for field,value in {
            'n_alphabet_valid':record['validation']['alphabet_valid'],
            'n_valid_complete':record['validation']['valid_complete'],
            'n_eos_terminated':record['validation'].get('eos_terminated',False),
            'n_flag_mismatch':bool(record['validation']['flag_mismatches']),
            'n_unknown_token_before_eos':record['validation'].get('unknown_token_before_eos',False),
            'n_unexpected_pad_before_eos':record['validation'].get('unexpected_pad_before_eos',False),
            'n_unexpected_decoder_start':record['validation'].get('unexpected_decoder_start',False),
            'n_sequence_token_mismatch':record['kind']=='generated' and not record['validation'].get('sequence_matches_tokens',False),
            'n_out_of_vocabulary':bool(record['validation'].get('out_of_vocabulary_ids',[])),
            'n_exact_training_match':record['exact_training_match'],
            'n_exact_training_reverse_complement_match':record['exact_training_reverse_complement_match'],
            'n_reported_alignment':identifier in best,'n_cm_any_included':record['cm_any_included'],
            'n_cm_any_strict':record['cm_any_strict'],'n_cm_expected_family_strict':record['cm_expected_family_strict'] is True,
            'n_unknown_family':not record['expected_cm_known'],
            'n_complete_cm_any_strict':record['validation']['valid_complete'] and record['cm_any_strict'],
            'n_complete_cm_expected_family_strict':record['validation']['valid_complete'] and record['cm_expected_family_strict'] is True}.items():a[field]+=int(value)
    write_jsonl(directory/'assessed_records.jsonl',records);write_jsonl(directory/'cm_hits.jsonl',cm)
    # The complete raw TSV is retained; avoid duplicating a potentially large
    # exhaustive alignment table in memory and a second JSONL representation.
    write_jsonl(directory/'top_training_local_alignments.jsonl',best.values())
    totals={}
    for group in aggregates.values():
        key=group['run'],group['kind']
        total=totals.setdefault(key,{'run':key[0],'kind':key[1]})
        for field,value in group.items():
            if field.startswith('n_'):total[field]=total.get(field,0)+value
    for group in [*aggregates.values(),*totals.values()]:
        n=group['n_records'];complete=group['n_valid_complete']
        group['cm_any_strict_rate_all_outputs']=group['n_cm_any_strict']/n if n else None
        group['cm_any_strict_rate_complete_outputs']=group['n_complete_cm_any_strict']/complete if complete else None
        known=n-group['n_unknown_family']
        group['cm_expected_family_strict_rate_known_family_outputs']=group['n_cm_expected_family_strict']/known if known else None
    report={'groups':list(aggregates.values()),'run_totals':list(totals.values()),'prepared_sha256':file_hash(directory/'prepared.json'),
        'cm_tblout_sha256':file_hash(cm_table),'mmseqs_tblout_sha256':file_hash(mm_table),
        'n_input_records':len(records),'selection':'none_all_outputs_and_failures_preserved',
        'cm_interpretation':manifest['interpretation'],
        'alignment_interpretation':'best reported local alignment by bits; both orientations; no-hit is not proof of novelty'}
    dump(directory/'summary.json',report)
    return report


def run(directory, cmsearch, mmseqs, threads):
    manifest=verify_prepared(directory)
    if (directory/'execution.json').exists() or (directory/'cmsearch.tbl').exists() or (directory/'mmseqs.tsv').exists():
        raise ValueError('assessment outputs already exist; use fresh output')
    programs={name:shutil.which(str(exe)) for name,exe in [('cmsearch',cmsearch),('mmseqs',mmseqs)]}
    if any(v is None for v in programs.values()):raise ValueError('assessment executable unavailable')
    cm_command=[programs['cmsearch'],'--cpu',str(threads),'-Z',str(manifest['two_strand_z_mb']),
        '--FZ',str(manifest['filter_z_mb']),'--acc','--noali','-E','10','--incE','0.01',
        '--tblout',str(directory/'cmsearch.tbl'),str(directory/'retron_models.cm'),str(directory/'pooled.fasta')]
    n=manifest['n_training']
    mm_command=[programs['mmseqs'],'easy-search',str(directory/'pooled.fasta'),str(directory/'training.fasta'),
        str(directory/'mmseqs.tsv'),str(directory/'mmseqs_work'),'--threads',str(threads),
        '--search-type','3','--prefilter-mode','2','--alignment-mode','3','--strand','2',
        '--min-seq-id','0','-c','0','-e','1000000','--max-seqs',str(n),'--max-accept',str(n),
        '--max-rejected',str(n),'--mask','0','--comp-bias-corr','0',
        '--format-output',','.join(MM_FIELDS),'--remove-tmp-files','1']
    receipt={'commands':[cm_command,mm_command],'programs':{name:{'path':path,'sha256':file_hash(path)} for name,path in programs.items()},
        'cmsearch_version':subprocess.run([programs['cmsearch'],'-h'],check=True,capture_output=True,text=True).stdout.splitlines()[:3],
        'mmseqs_version':subprocess.run([programs['mmseqs'],'version'],check=True,capture_output=True,text=True).stdout.strip()}
    dump(directory/'execution_started.json',receipt)
    for name,command in [('cmsearch',cm_command),('mmseqs',mm_command)]:
        with (directory/(name+'.stdout')).open('w') as stdout,(directory/(name+'.stderr')).open('w') as stderr:
            subprocess.run(command,stdout=stdout,stderr=stderr,check=True)
    dump(directory/'execution.json',receipt)
    return summarize(directory,directory/'cmsearch.tbl',directory/'mmseqs.tsv')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','run','parse','all'],default='all')
    parser.add_argument('--run',action='append',default=[],metavar='LABEL=DIRECTORY')
    parser.add_argument('--models',type=Path,default=Path('data/reference/rna_models'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=17);parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--cmsearch',default='outputs/tools/infernal-1.1.5/cmsearch')
    parser.add_argument('--mmseqs',default='mmseqs')
    parser.add_argument('--rna-tokenizer',type=Path,default=DEFAULT_TOKENIZER)
    args=parser.parse_args(argv)
    if args.threads<1:parser.error('threads must be positive')
    directory=args.output.resolve()
    if args.stage in ('prepare','all'):
        runs=[]
        for value in args.run:
            label,sep,path=value.partition('=')
            if not sep or not label or not path:parser.error('--run requires LABEL=DIRECTORY')
            runs.append((label,Path(path)))
        prepare(runs,args.models,directory,args.seed,args.rna_tokenizer)
    if args.stage in ('run','all'):result=run(directory,args.cmsearch,args.mmseqs,args.threads)
    elif args.stage=='parse':result=summarize(directory,directory/'cmsearch.tbl',directory/'mmseqs.tsv')
    else:result=json.loads((directory/'prepared.json').read_text())
    print(json.dumps(result))


if __name__=='__main__':main()
