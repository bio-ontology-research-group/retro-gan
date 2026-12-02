#!/usr/bin/env python3
"""Search all recovered locus contexts together using calibrated retron RNA CMs.

CM hits identify supported RNA regions, not complete transcripts or RT binding.
Defaults to PADLOC's 10 Mb statistical search space and 500 Mb filter convention.
For pooled searches use --z-mb auto: max(10 Mb, twice the target nucleotides).
An explicit search space smaller than the actual two-strand search is refused.
Reports all hits up to E=10; included hits use Infernal's explicit E<=0.01 default.

Defaults documented by upstream Infernal cmsearch.man:
https://github.com/EddyRivasLab/infernal/blob/master/documentation/man/cmsearch.man.in
Use --stage prepare without Infernal, then --stage parse --tblout FILE to parse
external results against the hash-verified prepared inputs.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from recover_rt_loci import reverse_complement


def checksum(path):
    digest=hashlib.sha256()
    with open(path,'rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def genomic_region(locus, seq_from, seq_to, relative_strand):
    a,b=sorted((seq_from,seq_to))
    context=locus['context_dna_rt_oriented']
    if not 1 <= a <= b <= len(context):raise ValueError('CM hit outside context bounds')
    if relative_strand not in ('+','-'):raise ValueError('invalid CM hit strand')
    if (relative_strand=='+' and seq_from>seq_to) or (relative_strand=='-' and seq_from<seq_to):
        raise ValueError('CM hit coordinates conflict with strand')
    reverse=locus['context_reverse_complemented']
    if reverse:
        end=locus['context_end_1based_inclusive']
        genomic_start,genomic_end=end-b+1,end-a+1
    else:
        start=locus['context_start_1based']
        genomic_start,genomic_end=start+a-1,start+b-1
    dna=context[a-1:b]
    if relative_strand=='-':dna=reverse_complement(dna)
    strand='-' if (relative_strand=='-') != reverse else '+'
    return {'rna_genomic_start_1based':genomic_start,'rna_genomic_end_1based_inclusive':genomic_end,
            'rna_genomic_strand':strand,'rna_segment_sequence':dna.replace('T','U'),
            'same_strand_as_candidate_rt':relative_strand=='+',
            'overlaps_candidate_rt_cds':not(genomic_end<int(locus['start_bp']) or genomic_start>int(locus['end_bp']))}


def parse_tblout(path, mapping):
    rows=[]
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):continue
        fields=line.split(maxsplit=17)
        if len(fields)<17:raise ValueError('malformed cmsearch tblout')
        target=fields[0]
        if target not in mapping:raise ValueError('unknown context target '+target)
        locus=mapping[target]
        if fields[16] not in ('!','?'):raise ValueError('unknown Infernal inclusion marker')
        numeric=[float(fields[n]) for n in (12,13,14,15)]
        if not all(math.isfinite(x) for x in numeric) or numeric[3]<0 or not 0<=numeric[0]<=1:
            raise ValueError('invalid CM hit statistics')
        posfrom,posto=int(fields[7]),int(fields[8])
        region=genomic_region(locus,posfrom,posto,fields[9])
        rows.append({'target_id':target,'gene_uid':locus['gene_uid'],'genome_id':locus['genome_id'],
                     'contig_id':locus['contig_id'],'rt_family_id':locus['fam_id'],
                     'cm_query_name':fields[2],'cm_accession':fields[3], 'model_type':fields[4],
                     'model_from':int(fields[5]),'model_to':int(fields[6]),
                     'context_seq_from':posfrom,'context_seq_to':posto,'relative_strand':fields[9],
                     'truncation':fields[10],'filter_pass':fields[11],'gc_fraction':float(fields[12]),
                     'bias':float(fields[13]),'bit_score':float(fields[14]),'evalue':float(fields[15]),
                     'infernal_included':fields[16]=='!','description':fields[17] if len(fields)>17 else '',
                     **region,'evidence_type':'covariance_model_supported_region_in_rt_candidate_context',
                     'rna_scope':'cm_matched_region',
                     'complete_transcript_boundaries':False,'binding_label':None,
                     'training_positive_eligible':False,
                     'pairing_status':'proximity_candidate; exact RT must be independently rescored; other RTs may exist'})
    return rows


def search_space_metadata(target_bases, requested_z_mb):
    """Infernal cmsearch counts both searched strands in effective database size."""
    if target_bases < 1:
        raise ValueError('search requires at least one target nucleotide')
    effective_mb=2*target_bases/1_000_000
    if str(requested_z_mb).lower()=='auto':
        chosen_mb=max(10.0,effective_mb)
        convention='max_PADLOC_10Mb_and_actual_pooled_two_strand_search_space'
    else:
        try:
            chosen_mb=float(requested_z_mb)
        except (ValueError,TypeError) as error:
            raise ValueError('--z-mb must be auto or a positive finite number') from error
        if not math.isfinite(chosen_mb) or chosen_mb<=0:
            raise ValueError('--z-mb must be auto or a positive finite number')
        if chosen_mb<effective_mb:
            raise ValueError(f'explicit --z-mb {chosen_mb} understates {target_bases} target bases searched on both strands ({effective_mb} Mb); use --z-mb auto or a larger value')
        convention='explicit_search_space_at_least_actual_pooled_two_strand_size'
    return {'actual_target_bases':target_bases,'searched_strand_factor':2,
            'effective_target_bases':2*target_bases,'effective_target_mb':effective_mb,
            'requested_z_mb':str(requested_z_mb),'statistical_search_space_mb':chosen_mb,
            'search_space_convention':convention}


def prepare_inputs(loci, models_dir, output, z_mb_request='10'):
    mapping={};invalid=[];total_nt=0
    seen=set()
    for n,line in enumerate(loci.read_text().splitlines(),1):
        row=json.loads(line)
        if row['status']!='recovered':invalid.append({'gene_uid':row['gene_uid'],'status':row['status']});continue
        if row['gene_uid'] in seen:raise ValueError('duplicate input gene identifier')
        seen.add(row['gene_uid'])
        context=row['context_dna_rt_oriented']
        start,end=int(row['context_start_1based']),int(row['context_end_1based_inclusive'])
        if not context or set(context)-set('ACGTRYSWKMBDHVN'):
            raise ValueError('context is not uppercase IUPAC DNA')
        if not 1<=start<=int(row['start_bp'])<=int(row['end_bp'])<=end or len(context)!=end-start+1:
            raise ValueError('context coordinates/length disagree with CDS')
        if not isinstance(row['context_reverse_complemented'],bool) or row['strand'] not in ('+','-') or row['context_reverse_complemented']!=(row['strand']=='-'):
            raise ValueError('context orientation disagrees with RT strand')
        target=f'locus_{n:06d}';mapping[target]=row;total_nt+=len(row['context_dna_rt_oriented'])
    if not mapping:raise ValueError('no recovered contexts available')
    search_space=search_space_metadata(total_nt,z_mb_request)
    models=sorted(models_dir.glob('*.cm'))
    if len(models)!=21:raise ValueError('expected exactly 21 retron covariance models')
    source_manifest_path=models_dir.parent/'manifest.json'
    source_manifest=json.loads(source_manifest_path.read_text())
    trusted={entry['path']:entry for entry in source_manifest['files']}
    inventory={};model_bytes=[]
    for model in models:
        raw=model.read_bytes()
        model_hash=hashlib.sha256(raw).hexdigest()
        source=trusted.get('cm/'+model.name)
        if source is None or source['sha256']!=model_hash:
            raise ValueError('model differs from source manifest: '+str(model))
        if not raw.startswith(b'INFERNAL1/') or raw.count(b'INFERNAL1/')!=1:
            raise ValueError('expected one Infernal covariance model per file: '+str(model))
        # The appended filter HMM has a separate NAME, sometimes "test".
        # Only the CM header defines the query identity emitted by cmsearch.
        header={line.split()[0]:line.split()[1:] for line in raw.decode().split('//',1)[0].splitlines() if line.strip() and line.split()[0] in {'NAME','ALPH','ECMLC','ECMGC','ECMLI','ECMGI'}}
        if header.get('ALPH')!=['RNA'] or not all(k in header for k in ('NAME','ECMLC','ECMGC','ECMLI','ECMGI')):
            raise ValueError('RNA model lacks name or E-value calibration: '+str(model))
        name=header['NAME'][0]
        if name in inventory:raise ValueError('duplicate CM query name')
        inventory[name]={'filename':model.name,'sha256':model_hash,'source_url':source['url']}
        model_bytes.append(raw)
    output.mkdir(parents=True,exist_ok=False)
    fasta=output/'contexts.fna';proteins=output/'rt_locus_proteins.faa'
    with fasta.open('w') as handle,proteins.open('w') as protein_out:
        for target,row in mapping.items():
            handle.write('>'+target+'\n'+row['context_dna_rt_oriented']+'\n')
            seq=row['protein_sequence_from_cds']
            if seq and '*' not in seq:protein_out.write('>'+target+'\n'+seq+'\n')
    (output/'target_mapping.json').write_text(json.dumps(mapping,indent=2)+'\n')
    bundle=output/'retron_models.cm'
    with bundle.open('wb') as handle:
        for raw in model_bytes:
            handle.write(raw);handle.write(b'\n')
    prepared={'n_contexts':len(mapping),'context_nucleotides':total_nt,'skipped_loci':invalid,
              'search_space':search_space,
              'n_models':len(inventory),'models':inventory,'loci_input_sha256':checksum(loci),
              'model_source_manifest_sha256':checksum(source_manifest_path),
              'model_source_repository':source_manifest.get('repository'),'model_source_commit':source_manifest.get('commit'),
              'prepared_file_sha256':{name:checksum(output/name) for name in ('contexts.fna','rt_locus_proteins.faa','target_mapping.json','retron_models.cm')}}
    (output/'prepared.json').write_text(json.dumps(prepared,indent=2)+'\n')
    return prepared


def annotate_ambiguity(rows, mapping):
    # This ambiguity check only covers recovered pilot RTs, not all genes.
    for row in rows:
        neighbors=[]
        for target,locus in mapping.items():
            if locus['genome_id']!=row['genome_id'] or locus['contig_id']!=row['contig_id']:continue
            gap=max(int(locus['start_bp'])-row['rna_genomic_end_1based_inclusive'], row['rna_genomic_start_1based']-int(locus['end_bp']),0)
            if gap<=10000:neighbors.append(locus['gene_uid'])
        row['known_pilot_rt_genes_within_10kb']=sorted(set(neighbors))
        row['multiple_pilot_rt_neighbors']=len(set(neighbors))>1
        row['nearby_rt_inventory_complete']=False
        row['same_region_other_contexts']=sorted({other['target_id'] for other in rows
            if other['target_id']!=row['target_id'] and all(other[k]==row[k] for k in
                ('genome_id','contig_id','rna_genomic_start_1based','rna_genomic_end_1based_inclusive','rna_genomic_strand'))})
        row['overlapping_region_other_contexts']=sorted({other['target_id'] for other in rows
            if other['target_id']!=row['target_id'] and all(other[k]==row[k] for k in ('genome_id','contig_id','rna_genomic_strand'))
            and other['rna_genomic_start_1based']<=row['rna_genomic_end_1based_inclusive']
            and row['rna_genomic_start_1based']<=other['rna_genomic_end_1based_inclusive']})
        row['overlapping_context_ambiguity']=bool(row['overlapping_region_other_contexts'])


def publish_hits(output, table, run_metadata=None):
    prepared=json.loads((output/'prepared.json').read_text())
    for name,expected in prepared['prepared_file_sha256'].items():
        if checksum(output/name)!=expected:raise ValueError('prepared input changed: '+name)
    mapping=json.loads((output/'target_mapping.json').read_text())
    rows=parse_tblout(table,mapping)
    table_hash=checksum(table)
    for index,row in enumerate(rows,1):
        model=prepared['models'].get(row['cm_query_name'])
        if model is None:raise ValueError('unrecognized CM query name in results')
        row['hit_id']=f'{table_hash[:16]}:{index}'
        row['provenance']={'loci_input_sha256':prepared['loci_input_sha256'],
            'cm_tblout_sha256':table_hash,'cm_filename':model['filename'],'cm_sha256':model['sha256'],
            'cm_source_url':model['source_url'],
            'context_sha256':hashlib.sha256(mapping[row['target_id']]['context_dna_rt_oriented'].encode()).hexdigest()}
    annotate_ambiguity(rows,mapping)
    with (output/'rna_region_hits.jsonl').open('w') as handle:
        for row in rows:handle.write(json.dumps(row)+'\n')
    summary={'stage':'retron_rna_covariance_model_annotation','slurm_job_id':os.environ.get('SLURM_JOB_ID'),
             **prepared,'cm_tblout_sha256':table_hash,'run_metadata':run_metadata,
             'search_execution_verified_by_this_process':run_metadata is not None,
             'n_reported_hits':len(rows),'n_included_hits':sum(row['infernal_included'] for row in rows),
             'n_contexts_with_included_hits':len({r['target_id'] for r in rows if r['infernal_included']}),
             'n_unique_included_genomic_regions':len({(r['genome_id'],r['contig_id'],r['rna_genomic_start_1based'],r['rna_genomic_end_1based_inclusive'],r['rna_genomic_strand']) for r in rows if r['infernal_included']}),
             'interpretation':'Supported RNA regions, potentially duplicate across overlapping contexts/models; not measured interactions or complete transcripts'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('run','prepare','parse'),default='run')
    p.add_argument('--loci',type=Path);p.add_argument('--models',type=Path)
    p.add_argument('--cmsearch',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tblout',type=Path)
    p.add_argument('--cpus',type=int,default=8)
    p.add_argument('--z-mb',default='10',help='statistical search size in Mb, or auto=max(10,2*target bases/1e6); undersized explicit values rejected')
    p.add_argument('--filter-z-mb',type=float,default=500.0)
    args=p.parse_args(argv)
    if args.cpus<1 or not math.isfinite(args.filter_z_mb) or args.filter_z_mb<=0:
        p.error('positive finite resource/search-space values required')
    if args.stage=='parse':
        summary=publish_hits(args.output,args.tblout or args.output/'cmsearch.tbl')
    else:
        if args.loci is None or args.models is None:p.error('--loci and --models are required for prepare/run')
        if args.stage=='run' and args.cmsearch is None:p.error('--cmsearch is required for run')
        prepared=prepare_inputs(args.loci,args.models,args.output,args.z_mb)
        if args.stage=='prepare':
            print(json.dumps(prepared),flush=True)
            return
        table=args.output/'cmsearch.tbl'
        chosen_z=prepared['search_space']['statistical_search_space_mb']
        command=[str(args.cmsearch),'--cpu',str(args.cpus),'-Z',str(chosen_z),'--FZ',str(args.filter_z_mb),
                 '--acc','--noali','-E','10','--incE','0.01','--tblout',str(table),str(args.output/'retron_models.cm'),str(args.output/'contexts.fna')]
        executable_hash=checksum(args.cmsearch)
        start=time.monotonic();print('Running '+json.dumps(command),flush=True)
        with (args.output/'cmsearch.stdout').open('w') as stdout,(args.output/'cmsearch.stderr').open('w') as stderr:
            subprocess.run(command,stdout=stdout,stderr=stderr,check=True)
        metadata={'command':command,'cmsearch_executable_sha256':executable_hash,
                  'reporting_evalue':10.0,'inclusion_evalue':0.01,**prepared['search_space'],
                  'filter_search_space_mb':args.filter_z_mb,
                  'elapsed_seconds':round(time.monotonic()-start,3)}
        summary=publish_hits(args.output,table,metadata)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
