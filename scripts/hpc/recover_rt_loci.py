#!/usr/bin/env python3
"""Recover locus coordinates and bounded exact CDS/context from SPIRE archives.

Never labels an arbitrary flank as ncRNA. Family members are candidate RTs until
locus proteins are rescored. Translation assumes bacterial table 11 and records
that assumption. Outputs are provenance-bearing discovery records, not positives.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import os
import resource
from pathlib import Path
import subprocess
import tarfile
import time


def sql_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def run_sql(duckdb, sql):
    run = subprocess.run([str(duckdb), '-json', '-c', sql], capture_output=True, text=True, check=True)
    return json.loads(run.stdout) if run.stdout.strip() else []


def reverse_complement(sequence):
    return sequence.translate(str.maketrans('ACGTRYSWKMBDHVNacgtryswkmbdhvn', 'TGCAYRSWMKVHDBNtgcayrswmkvhdbn'))[::-1]


def translate_cds(dna, partial_start=False):
    bases = 'TCAG'
    amino = 'FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG'
    codons = {a+b+c: aa for (a,b,c), aa in zip(((a,b,c) for a in bases for b in bases for c in bases), amino)}
    seq = dna.upper()
    protein = ''.join(codons.get(seq[i:i+3], 'X') for i in range(0, len(seq)-2, 3))
    if not partial_start and seq[:3] in {'TTG','CTG','ATT','ATC','ATA','ATG','GTG'} and protein:
        protein = 'M' + protein[1:]
    return protein[:-1] if protein.endswith('*') else protein


def parse_fasta(text):
    result = {}; key = None; lines = []
    for line in text.splitlines():
        if line.startswith('>'):
            if key is not None:
                if key in result: raise ValueError('duplicate contig identifier')
                result[key] = ''.join(lines).upper()
            key = line[1:].split()[0]; lines = []
        elif key is not None: lines.append(line.strip())
    if key is not None:
        if key in result: raise ValueError('duplicate contig identifier')
        result[key] = ''.join(lines).upper()
    return result


def extract_locus(row, contigs, flank):
    contig = contigs.get(row['contig_id'])
    if contig is None: return {'gene_uid':row['gene_uid'], 'status':'contig_missing'}
    start, end = int(row['start_bp']), int(row['end_bp'])
    if not 1 <= start <= end <= len(contig):
        return {'gene_uid':row['gene_uid'], 'status':'invalid_coordinates'}
    strand = row['strand']
    if strand not in ('+', '-'):
        return {'gene_uid':row['gene_uid'], 'status':'invalid_strand'}
    lo, hi = max(1,start-flank), min(len(contig),end+flank)
    cds = contig[start-1:end]; context = contig[lo-1:hi]
    if strand == '-': cds, context = reverse_complement(cds), reverse_complement(context)
    # All edge calls remain flagged; exact partial-start state is absent in index.
    partial = bool(row.get('is_contig_edge', 0))
    protein = translate_cds(cds, partial_start=partial)
    flags=[]
    if len(cds)%3: flags.append('cds_length_not_multiple_of_three')
    if set(cds) - set('ACGTRYSWKMBDHVN'): flags.append('unsupported_dna_characters')
    if cds[:3] not in {'TTG','CTG','ATT','ATC','ATA','ATG','GTG'}: flags.append('no_table11_start_codon')
    if cds[-3:] not in {'TAA','TAG','TGA'}: flags.append('no_terminal_stop_codon')
    if row.get('aa_len') is not None and len(protein) != int(row['aa_len']): flags.append('translation_length_mismatch_index')
    if '*' in protein: flags.append('internal_stop')
    if 'X' in protein: flags.append('ambiguous_translation')
    if partial: flags.append('contig_edge_partial_start_unknown')
    return {**row, 'status':'recovered', 'evidence_type':'candidate_rt_locus',
            'binding_label':None, 'rna_sequence':None,
            'cds_dna':cds, 'protein_sequence_from_cds':protein,
            'translation_table':11, 'translation_flags':flags,
            'coordinate_convention':'1-based inclusive; source Pyrodigal Gene.begin/Gene.end',
            'context_dna_rt_oriented':context, 'context_start_1based':lo,
            'context_end_1based_inclusive':hi, 'context_reverse_complemented':strand=='-',
            'contig_length':len(contig), 'context_left_truncated':lo>start-flank,
            'context_right_truncated':hi<end+flank,
            'cds_sha256':hashlib.sha256(cds.encode()).hexdigest(),
            'protein_sha256':hashlib.sha256(protein.encode()).hexdigest(),
            'rna_boundary_status':'not_annotated'}


def members(args):
    out=args.output; out.mkdir(parents=True, exist_ok=False)
    temp=out/'ducktmp';temp.mkdir()
    settings=f"SET threads={args.cpus}; SET memory_limit='6GB'; SET temp_directory={sql_quote(temp)};\n"
    paths = sorted(args.gene_directory.glob(args.gene_glob))
    if not paths: raise ValueError('no gene shards matched')
    shards=[]
    for path in paths:
        dest=out/(path.stem+'_rt_members.parquet')
        sql=settings+f"""
        COPY (
          SELECT g.*, CAST(h.full_sequence_score AS DOUBLE) AS representative_rt_score,
                 CAST(h.full_sequence_evalue AS DOUBLE) AS representative_rt_evalue,
                 h.evidence_tier AS representative_evidence_tier
          FROM read_parquet({sql_quote(path)}) g
          INNER JOIN read_csv({sql_quote(args.hits)}, delim='\t', header=true, all_varchar=true) h
            ON g.fam_id = h.protein_id
          WHERE h.evidence_tier='spire_score_candidate'
        ) TO {sql_quote(dest)} (FORMAT PARQUET, COMPRESSION ZSTD);
        SELECT count(*) AS n_loci, count(DISTINCT genome_id) AS n_genomes,
               count(DISTINCT fam_id) AS n_families FROM read_parquet({sql_quote(dest)});
        """
        counts=run_sql(args.duckdb,sql)[-1]
        shards.append({'source':str(path),'source_bytes':path.stat().st_size,
                       'source_mtime_ns':path.stat().st_mtime_ns,'output':str(dest),**counts})
        print(json.dumps(shards[-1]),flush=True)
    # Deterministic bounded extraction shortlist; count statistics above remain
    # complete. Bounded pilot is a pipeline check, not a diversity benchmark.
    parquet_list='['+','.join(sql_quote(s['output']) for s in shards)+']'
    shortlist=run_sql(args.duckdb, settings+f"""
       SELECT * FROM read_parquet({parquet_list})
       ORDER BY genome_id, contig_id, start_bp, gene_uid LIMIT {args.limit};
    """)
    with (out/'pilot_loci.jsonl').open('w') as handle:
        for row in shortlist: handle.write(json.dumps(row)+'\n')
    summary={'stage':'members','shards':shards,'pilot_limit':args.limit,'pilot_loci':len(shortlist), 'pilot_sampling':'deterministic genome/contig/coordinate order; biased pipeline test, not a diversity benchmark',
             'hits_sha256':hashlib.sha256(args.hits.read_bytes()).hexdigest(),
             'member_evidence':'family_association_only; exact proteins require rescoring',
             'slurm_job_id':os.environ.get('SLURM_JOB_ID')}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


def export_members(args):
    """Reuse the completed small member tables without rescanning source indexes."""
    source_summary = args.members / 'summary.json'
    metadata = json.loads(source_summary.read_text())
    paths = sorted(args.members.glob('*_rt_members.parquet'))
    if len(paths) != len(metadata['shards']):
        raise ValueError('member shard count differs from completed-stage summary')
    parquet_list = '[' + ','.join(sql_quote(p) for p in paths) + ']'
    rows = run_sql(args.duckdb, f"""
        SET threads={args.cpus}; SET memory_limit='6GB';
        SELECT * FROM read_parquet({parquet_list})
        ORDER BY genome_id, contig_id, start_bp, gene_uid;
    """)
    expected = sum(s['n_loci'] for s in metadata['shards'])
    if len(rows) != expected or len(rows) != args.expected_count:
        raise ValueError('member count differs from reviewed full-harvest scope')
    if len({r['gene_uid'] for r in rows}) != len(rows):
        raise ValueError('duplicate gene identifiers in member tables')
    if any(r['source_db'] != 'spire_v1' for r in rows):
        raise ValueError('non-SPIRE member in full harvest')
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'all_loci.jsonl').open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')
    summary = {
        'stage': 'export_existing_members', 'n_loci': len(rows),
        'n_genomes': len({r['genome_id'] for r in rows}),
        'n_families': len({r['fam_id'] for r in rows}),
        'selection': 'all previously identified SPIRE members of high-scoring representative families',
        'member_summary_sha256': hashlib.sha256(source_summary.read_bytes()).hexdigest(),
        'member_file_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'interpretation': 'family association only; exact RTs require rescoring; no binding labels',
    }
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


def process_resources():
    """Small Linux process/cgroup snapshot; missing accounting stays explicit."""
    result = {'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    try:
        result['process_memory'] = [line for line in Path('/proc/self/status').read_text().splitlines()
                                    if line.startswith(('VmRSS:', 'VmHWM:', 'VmSize:'))]
        groups = Path('/proc/self/cgroup').read_text().splitlines()
        for line in groups:
            hierarchy, controllers, relative = line.split(':', 2)
            if hierarchy == '0' and not controllers:
                base = Path('/sys/fs/cgroup') / relative.lstrip('/')
                result['cgroup_memory'] = {name: (base/name).read_text().strip()
                    for name in ('memory.current', 'memory.peak', 'memory.max', 'memory.events')
                    if (base/name).is_file()}
    except (OSError, ValueError) as exc:
        result['accounting_unavailable'] = str(exc)
    return result


def extract(args):
    args.output.mkdir(parents=True, exist_ok=False)
    wanted={}
    for line in args.loci.read_text().splitlines():
        row=json.loads(line)
        if row['source_db']!='spire_v1': raise ValueError('SPIRE extractor received non-SPIRE locus')
        wanted.setdefault(row['genome_id'],[]).append(row)
    found=set();n=0; visited=0; statuses=Counter()
    print(f'Opening SPIRE archive for {len(wanted)} genomes', flush=True)
    print(json.dumps({'stage':'extraction_start', **process_resources()}), flush=True)
    with (args.output/'candidate_loci.jsonl').open('w') as output, tarfile.open(args.spire_tar, 'r:') as archive:
        for member in (archive if wanted else []):
            visited += 1
            if visited % 10000 == 0: print(f'Archive members inspected={visited}; recovered genomes={len(found)}', flush=True)
            if not member.isfile() or not member.name.endswith('.fa.gz'):continue
            genome=Path(member.name).name[:-6]
            if genome not in wanted:continue
            if genome in found:raise ValueError('duplicate genome archive member: '+genome)
            print(f'Reading genome {genome}, compressed bytes={member.size}', flush=True)
            handle=archive.extractfile(member)
            if handle is None:continue
            raw=handle.read();contigs=parse_fasta(gzip.decompress(raw).decode('ascii'))
            for row in wanted[genome]:
                record=extract_locus(row,contigs,args.flank)
                record.update(source_archive=str(args.spire_tar),source_member=member.name,
                              source_member_sha256=hashlib.sha256(raw).hexdigest())
                output.write(json.dumps(record)+'\n');n+=1
                statuses[record['status']] += 1
            # Lustre may choose a multi-MiB default Python buffer. Flush each
            # genome so partial results remain visible after an external kill.
            output.flush()
            found.add(genome)
            if len(found) == 1 or len(found) % 25 == 0:
                print(json.dumps({'stage':'extraction_progress', 'genomes':len(found),
                    'loci_written':n, 'statuses':dict(statuses),
                    'output_bytes':os.fstat(output.fileno()).st_size,
                    **process_resources()}), flush=True)
            if len(found)==len(wanted):break
        missing=sorted(set(wanted)-found)
        for genome in missing:
            for row in wanted[genome]:
                output.write(json.dumps({**row, 'status':'genome_missing_in_archive', 'rna_sequence':None, 'binding_label':None, 'source_archive':str(args.spire_tar)})+'\n')
                n += 1
                statuses['genome_missing_in_archive'] += 1
    summary={'stage':'bounded_spire_locus_extraction','n_requested_genomes':len(wanted),
             'n_found_genomes':len(found),'n_output_loci':n,'missing_genomes':missing,
             'output_status_counts':dict(statuses), 'final_resources':process_resources(),
             'flank_nt':args.flank,'source_archive':str(args.spire_tar),
             'source_archive_bytes':args.spire_tar.stat().st_size,
             'source_archive_mtime_ns':args.spire_tar.stat().st_mtime_ns,
             'loci_input_sha256':hashlib.sha256(args.loci.read_bytes()).hexdigest(),
             'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
             'interpretation':'exact locus sequences; no confirmed ncRNA boundary or binding labels'}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='stage',required=True)
    m=sub.add_parser('members');m.add_argument('--duckdb',type=Path,required=True)
    m.add_argument('--gene-directory',type=Path,required=True);m.add_argument('--gene-glob',default='spire_s*.parquet')
    m.add_argument('--hits',type=Path,required=True);m.add_argument('--cpus',type=int,default=8)
    m.add_argument('--limit',type=int,default=100);m.add_argument('--output',type=Path,required=True)
    x=sub.add_parser('export-members');x.add_argument('--members',type=Path,required=True)
    x.add_argument('--duckdb',type=Path,required=True);x.add_argument('--cpus',type=int,default=8)
    x.add_argument('--expected-count',type=int,required=True);x.add_argument('--output',type=Path,required=True)
    e=sub.add_parser('extract-spire');e.add_argument('--loci',type=Path,required=True)
    e.add_argument('--spire-tar',type=Path,required=True);e.add_argument('--flank',type=int,default=10000)
    e.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.stage=='members':
        if args.cpus<1 or args.limit<1:p.error('positive CPU and limit required')
        members(args)
    elif args.stage=='export-members':
        if args.cpus<1 or args.expected_count<1:p.error('positive CPU and expected count required')
        export_members(args)
    else:
        if args.flank<0:p.error('nonnegative flank required')
        extract(args)


if __name__=='__main__':main()
