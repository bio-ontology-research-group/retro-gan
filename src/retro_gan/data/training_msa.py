"""Frozen training-only RT alignments for one separate Boltz calibration case."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

PAIRS_SHA = 'ea2b365c9a79be5c5af4000af65de2f3d2e07ab3b259504b0398a9a14a1937ca'
SPLIT_SHA = '5a4ab2560b7f870644f529204c304bd3edfa55cb9e70d391e110989f41b17062'
PILOT_INPUT_SHA = '66891ebdb760a988ed77d9cabe3b14883e793d46c4808ab5734d6e656f252fcd'
QUERY_SHA = '523c29ad804c01e6bbbeb0d523ec20f7d7bc084e4e0626752b2ee12659a063a2'
FIELDS = 'query,target,evalue,fident,qstart,qend,qlen,tstart,tend,tlen,qcov,tcov,qaln,taln'.split(',')
POLICY = {'max_evalue': 1e-3, 'minimum_query_coverage': 0.5, 'iterations': 1,
          'neff_identity': 0.8, 'neff_minimum_shared_query_fraction': 0.5,
          'neff_definition': 'sum_i 1/n_i; n_i includes self and rows with identity>=0.80 on shared nongap query columns AND shared coverage>=0.50 of full query. No donor removal by this weighting.',
          'no_external_uploads': True, 'donor_split': 'train', 'sequence_order': 'ascending full RT SHA256',
          'query_first': True, 'one_local_alignment_per_donor': True,
          'A3M_semantics': 'uppercase/gap at each query position; lowercase target insertions where query alignment is gap; unaligned query ends padded with gaps. Unaligned donor flanks excluded, never invented.'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seqsha(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def prepare(pairs, split, pilot_input, output):
    if sha(pairs) != PAIRS_SHA or sha(split) != SPLIT_SHA or sha(pilot_input) != PILOT_INPUT_SHA:
        raise ValueError('Frozen source hash mismatch')
    if output.exists():
        raise ValueError('Preparation output must be new')
    assignments = json.loads(split.read_text())
    assert assignments['status'] == 'frozen' and assignments['pairs_sha256'] == PAIRS_SHA
    rows = [json.loads(x) for x in pairs.read_text().splitlines()]
    assert set(assignments['assignments']) == {r['pair_id'] for r in rows}
    donors = defaultdict(list)
    sequences = {}
    for r in rows:
        a = assignments['assignments'][r['pair_id']]
        for key in ('split', 'rt_sha256', 'rna_sha256', 'evaluation_group', 'rt_cluster', 'rna_cluster', 'locus_cluster'):
            if r[key] != a[key]:
                raise ValueError('Frozen assignment differs: ' + r['pair_id'])
        if a['split'] != 'train':
            continue
        if seqsha(r['rt_sequence']) != a['rt_sha256'] or set(r['rt_sequence']) - set('ACDEFGHIKLMNPQRSTVWY'):
            raise ValueError('Invalid donor RT sequence')
        donors[a['rt_sha256']].append({'pair_id': r['pair_id'], 'evaluation_group': a['evaluation_group'], 'split': 'train'})
        sequences[a['rt_sha256']] = r['rt_sequence']
    assert sum(map(len, donors.values())) == 990 and len(sequences) == 988
    payload = json.loads(pilot_input.read_text())
    query = payload['sequences'][0]['protein']['sequence']
    assert len(query) == 586 and seqsha(query) == QUERY_SHA and sequences[QUERY_SHA] == query
    output.mkdir(parents=True)
    (output / 'query.fasta').write_text('>query\n' + query + '\n')
    (output / 'donors.fasta').write_text(''.join('>rt_' + key + '\n' + sequences[key] + '\n' for key in sorted(sequences)))
    write(output / 'donor_index.json', {key: {'sequence': sequences[key], 'source_train_pairs': sorted(donors[key], key=lambda r: r['pair_id'])} for key in sorted(sequences)})
    write(output / 'prepared.json', {'policy': POLICY, 'pairs_sha256': PAIRS_SHA, 'split_manifest_sha256': SPLIT_SHA, 'pilot_input_sha256': PILOT_INPUT_SHA, 'query_sha256': QUERY_SHA, 'query_length': len(query), 'n_train_pairs': 990, 'n_unique_donor_RTs': 988, 'no_validation_or_test_donors': True, 'own_query_in_donors': True, 'files': {n: sha(output / n) for n in ('query.fasta', 'donors.fasta', 'donor_index.json')}, 'preparer_source_sha256': sha(__file__)})


def aligned_a3m(query, target, qstart, qend, tstart, tend, qaln, taln):
    """Audit 1-based inclusive local alignment and preserve genuine insertions."""
    if not (1 <= qstart <= qend <= len(query) and 1 <= tstart <= tend <= len(target)):
        raise ValueError('Alignment endpoint outside sequence')
    if len(qaln) != len(taln) or qaln.replace('-', '') != query[qstart - 1:qend] or taln.replace('-', '') != target[tstart - 1:tend]:
        raise ValueError('Backtrace does not recover exact aligned sequence intervals')
    out = ['-' * (qstart - 1)]
    for q, t in zip(qaln, taln):
        if q == '-' and t == '-':
            raise ValueError('Double-gap alignment column')
        out.append(t.lower() if q == '-' else t)
    out.append('-' * (len(query) - qend))
    result = ''.join(out)
    if len(''.join(c for c in result if not c.islower())) != len(query):
        raise ValueError('A3M query-column count changed')
    if result.replace('-', '').upper() != target[tstart - 1:tend]:
        raise ValueError('A3M changed aligned donor sequence')
    return result


def depth_statistics(rows):
    columns = [''.join(c for c in row if not c.islower()) for row in rows]
    length = len(columns[0])
    if any(len(row) != length for row in columns):
        raise ValueError('Inconsistent query-column lengths')
    neighbors = [1] * len(rows)
    for i, first in enumerate(columns):
        for j in range(i):
            second = columns[j]
            shared = [(a, b) for a, b in zip(first, second) if a != '-' and b != '-']
            if len(shared) >= POLICY['neff_minimum_shared_query_fraction'] * length and sum(a == b for a, b in shared) / len(shared) >= POLICY['neff_identity']:
                neighbors[i] += 1;neighbors[j] += 1
    return {'raw_depth_including_query': len(rows), 'unique_query_aligned_rows': len(set(columns)), 'per_column_nongap_depth': [sum(row[i] != '-' for row in columns) for i in range(length)], 'row_query_nongap_coverage': [sum(c != '-' for c in row) / length for row in columns], 'neff': sum(1 / n for n in neighbors), 'neighbor_counts': neighbors, 'neff_definition': POLICY['neff_definition'], 'query_row_counts_toward_depth': True}


def run(output, executable, threads=4):
    prepared = json.loads((output / 'prepared.json').read_text())
    if prepared['policy'] != POLICY or prepared['preparer_source_sha256'] != sha(__file__):
        raise ValueError('Prepared policy/source changed')
    for p, digest in prepared['files'].items():
        if sha(output / p) != digest:
            raise ValueError('Prepared donor/input hash changed')
    if (output / 'alignment_execution.json').exists() or (output / 'alignments.tsv').exists():
        raise ValueError('Alignment already attempted; preserve it')
    binary = Path(shutil.which(executable) or executable).resolve()
    command = [str(binary), 'easy-search', str(output / 'query.fasta'), str(output / 'donors.fasta'), str(output / 'alignments.tsv'), str(output / 'mmseqs_work'), '--threads', str(threads), '--prefilter-mode', '2', '--search-type', '1', '--alignment-mode', '3', '-a', '1', '--num-iterations', '1', '--min-seq-id', '0', '-e', '0.001', '-c', '0.5', '--cov-mode', '2', '--max-seqs', '988', '--max-accept', '988', '--max-rejected', '988', '--format-output', ','.join(FIELDS), '--remove-tmp-files', '1']
    receipt = {'status': 'running', 'command': command, 'binary_sha256': sha(binary), 'version': subprocess.check_output([str(binary), 'version'], text=True).strip(), 'prepared_sha256': sha(output / 'prepared.json'), 'source_sha256': sha(__file__)}
    write(output / 'alignment_execution.json', receipt)
    with (output / 'mmseqs.log').open('w') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    receipt.update(status='completed' if result.returncode == 0 else 'failed', returncode=result.returncode)
    write(output / 'alignment_execution.json', receipt)
    if result.returncode:
        raise RuntimeError('Native MMseqs alignment failed; log preserved')
    donors = json.loads((output / 'donor_index.json').read_text())
    query = donors[QUERY_SHA]['sequence']
    accepted = []
    for line in (output / 'alignments.tsv').read_text().splitlines():
        parts = line.split('\t')
        if len(parts) != len(FIELDS):
            raise ValueError('Wrong MMseqs alignment columns')
        hit = dict(zip(FIELDS, parts))
        key = hit['target'].removeprefix('rt_')
        if hit['query'] != 'query' or key not in donors:
            raise ValueError('Unexpected query or nontraining donor')
        if int(hit['qlen']) != len(query) or int(hit['tlen']) != len(donors[key]['sequence']):
            raise ValueError('Alignment full sequence length mismatch')
        qs, qe, ts, te = [int(hit[f]) for f in ('qstart', 'qend', 'tstart', 'tend')]
        a3m = aligned_a3m(query, donors[key]['sequence'], qs, qe, ts, te, hit['qaln'], hit['taln'])
        # Independently enforce the preregistered thresholds, retaining raw output.
        if not 0 <= float(hit['evalue']) <= POLICY['max_evalue'] or (qe - qs + 1) / len(query) < POLICY['minimum_query_coverage']:
            raise ValueError('Native alignment violates fixed hit policy')
        if key == QUERY_SHA:
            continue
        accepted.append({'rt_sha256': key, 'a3m': a3m, 'alignment': hit})
    if len({r['rt_sha256'] for r in accepted}) != len(accepted):
        raise ValueError('Multiple alignments for one donor; no arbitrary best-hit selection')
    accepted.sort(key=lambda r: r['rt_sha256'])
    (output / 'protein.a3m').write_text('>query\n' + query + '\n' + ''.join('>rt_' + r['rt_sha256'] + '\n' + r['a3m'] + '\n' for r in accepted))
    write(output / 'aligned_donors.json', accepted)
    stats = depth_statistics([query] + [r['a3m'] for r in accepted])
    write(output / 'alignment_manifest.json', {'status': 'training_only_A3M_audited', 'prepared_sha256': sha(output / 'prepared.json'), 'execution_sha256': sha(output / 'alignment_execution.json'), 'policy': POLICY, 'query_sha256': QUERY_SHA, 'own_query_included_once': True, 'donor_hits_excluding_query': len(accepted), 'files': {n: sha(output / n) for n in ('protein.a3m', 'alignments.tsv', 'aligned_donors.json')}, 'depth': stats, 'scope': 'one post-v1 TRAIN-only protein-MSA calibration; RNA unchanged; no binding or experimental structure correctness claim'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['prepare', 'align'], required=True);p.add_argument('--output', type=Path, required=True)
    p.add_argument('--pairs', type=Path, default=Path('data/benchmark/full5518_model_v1/model_pairs.jsonl'));p.add_argument('--split', type=Path, default=Path('data/benchmark/full5518_model_v1/split_manifest.json'));p.add_argument('--pilot-input', type=Path, default=Path('data/structure_reference/boltz_panel_v1/inputs/train_a9d3ec82f5a81610.yaml'));p.add_argument('--mmseqs', default='mmseqs');p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    if a.phase == 'prepare':prepare(a.pairs, a.split, a.pilot_input, a.output)
    else:run(a.output, a.mmseqs, a.threads)


if __name__ == '__main__':main()
