#!/usr/bin/env python3
"""Screen protein representatives with the released SPIRE global retron RT HMM.

Reports candidate RTs only: this does not identify ncRNA boundaries or establish
binding. Low-score significant hits remain explicit because the published 160-bit
filter excludes some known retron references.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
import time


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def as_text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def tier(score, evalue, score_cutoff=160.0, evalue_cutoff=1e-10):
    if evalue > evalue_cutoff:
        return 'not_reported'
    return 'spire_score_candidate' if score >= score_cutoff else 'significant_below_score_cutoff'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fasta', required=True, type=Path)
    parser.add_argument('--hmm', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--cpus', type=int, default=8)
    parser.add_argument('--database-size', type=int, default=None, help='Statistical protein database size Z; default is all input sequences. Use original catalog size for bounded rescoring.')
    parser.add_argument('--score-cutoff', type=float, default=160.0)
    parser.add_argument('--evalue-cutoff', type=float, default=1e-10)
    args = parser.parse_args()
    if args.cpus < 1 or args.evalue_cutoff <= 0:
        parser.error('positive CPU count and E-value threshold are required')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('output directory must be absent or empty; use a new run directory')
    import pyhmmer
    start = time.time()
    args.output.mkdir(parents=True, exist_ok=True)
    alphabet = pyhmmer.easel.Alphabet.amino()
    with pyhmmer.easel.SequenceFile(args.fasta, digital=True, alphabet=alphabet) as handle:
        seqs = handle.read_block()
    if not seqs:
        raise ValueError('empty protein database')
    database_size = args.database_size if args.database_size is not None else len(seqs)
    if database_size < len(seqs):
        raise ValueError('database-size must not be smaller than the input sequence count')
    names = [as_text(seq.name) for seq in seqs]
    if len(set(names)) != len(names):
        raise ValueError('duplicate protein identifiers: resolve before locus mapping')
    with pyhmmer.plan7.HMMFile(args.hmm) as handle:
        profiles = list(handle)
    if len(profiles) != 1:
        raise ValueError('expected exactly one global RT profile')
    print(f'Scanning {len(seqs)} proteins using {args.cpus} CPUs', flush=True)
    # A full database search preserves the statistical search space. Explicit Z
    # prevents a parallel shard implementation from accidentally changing E-values.
    results = next(pyhmmer.hmmer.hmmsearch(
        profiles[0], seqs, cpus=args.cpus, parallel='targets',
        E=args.evalue_cutoff, incE=args.evalue_cutoff, Z=database_size))
    rows = []
    domains = []
    for hit in results:
        if not hit.reported or hit.evalue > args.evalue_cutoff:
            continue
        name = as_text(hit.name)
        row = dict(protein_id=name, profile=as_text(profiles[0].name),
                   full_sequence_score=float(hit.score), full_sequence_evalue=float(hit.evalue),
                   evidence_tier=tier(hit.score, hit.evalue, args.score_cutoff, args.evalue_cutoff),
                   sequence_length=int(hit.length))
        rows.append(row)
        for domain in hit.domains:
            aln = domain.alignment
            domains.append(dict(protein_id=name, domain_score=float(domain.score),
                                independent_evalue=float(domain.i_evalue),
                                conditional_evalue=float(domain.c_evalue),
                                hmm_from=int(aln.hmm_from), hmm_to=int(aln.hmm_to),
                                target_from=int(aln.target_from), target_to=int(aln.target_to),
                                envelope_from=int(domain.env_from), envelope_to=int(domain.env_to)))
    columns = ['protein_id','profile','full_sequence_score','full_sequence_evalue','evidence_tier','sequence_length']
    with (args.output / 'rt_hits.tsv').open('w') as handle:
        writer = csv.DictWriter(handle, columns, delimiter='\t'); writer.writeheader(); writer.writerows(rows)
    dcols = ['protein_id','domain_score','independent_evalue','conditional_evalue','hmm_from','hmm_to','target_from','target_to','envelope_from','envelope_to']
    with (args.output / 'rt_domains.tsv').open('w') as handle:
        writer = csv.DictWriter(handle, dcols, delimiter='\t'); writer.writeheader(); writer.writerows(domains)
    selected = {r['protein_id'] for r in rows}
    with (args.output / 'rt_candidates.faa').open('w') as handle:
        for seq in seqs:
            if as_text(seq.name) in selected:
                handle.write('>' + as_text(seq.name) + '\n' + seq.textize().sequence + '\n')
    with (args.output / 'hmmsearch.tbl').open('wb') as handle:
        results.write(handle, format='targets')
    summary = dict(schema_version='1.0', input_fasta=str(args.fasta.resolve()),
                   input_sha256=sha256(args.fasta), hmm_path=str(args.hmm.resolve()),
                   hmm_sha256=sha256(args.hmm), pyhmmer_version=pyhmmer.__version__,
                   n_input_proteins=len(seqs), n_significant_hits=len(rows),
                   n_spire_score_candidates=sum(r['evidence_tier']=='spire_score_candidate' for r in rows),
                   n_significant_below_score_cutoff=sum(r['evidence_tier']=='significant_below_score_cutoff' for r in rows),
                   score_cutoff=args.score_cutoff, evalue_cutoff=args.evalue_cutoff,
                   cpus=args.cpus, database_Z=database_size, command=[sys.executable, *sys.argv],
                   slurm={key: os.environ.get(key) for key in ('SLURM_JOB_ID', 'SLURM_JOB_PARTITION', 'SLURM_CPUS_PER_TASK', 'SLURMD_NODENAME')}, elapsed_seconds=round(time.time()-start, 3),
                   interpretation='RT sequence candidates only; not RNA pairs or binding labels')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
