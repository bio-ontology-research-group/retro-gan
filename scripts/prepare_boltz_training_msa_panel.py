#!/usr/bin/env python3
"""Prepare every frozen Boltz case with the same training-only RT donor database."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

from retro_gan.data import training_msa as frozen

PLAN_SHA = 'acff7537c22e0440cc00ff20a7afdcc4b024b125b9c1b79b5cb770eb277c9b63'
FROZEN_HELPER_SHA = '19838b0c99105cb994af19fb9b5aa5e46a04df8925ca4cce998170876c2a78ed'


def build_case(query, donors, hits):
    """Keep each eligible training hit once; own query is a separate first row."""
    accepted = []
    for hit in hits:
        key = hit['target'].removeprefix('rt_')
        if key not in donors:
            raise ValueError('Alignment target is outside frozen TRAIN donor database')
        target = donors[key]['sequence']
        if int(hit['qlen']) != len(query) or int(hit['tlen']) != len(target):
            raise ValueError('Full sequence lengths differ from alignment')
        qs, qe, ts, te = [int(hit[f]) for f in ('qstart', 'qend', 'tstart', 'tend')]
        row = frozen.aligned_a3m(query, target, qs, qe, ts, te, hit['qaln'], hit['taln'])
        if not 0 <= float(hit['evalue']) <= frozen.POLICY['max_evalue'] or (qe - qs + 1) / len(query) < frozen.POLICY['minimum_query_coverage']:
            raise ValueError('Alignment violates frozen hit thresholds')
        if key == frozen.seqsha(query):
            continue
        accepted.append({'rt_sha256': key, 'a3m': row, 'alignment': hit})
    if len({r['rt_sha256'] for r in accepted}) != len(accepted):
        raise ValueError('Multiple alignments for one donor')
    accepted.sort(key=lambda r: r['rt_sha256'])
    return accepted


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=Path('configs/joint_codesign/boltz_full49_training_msa_condition_v1.json'))
    p.add_argument('--output', type=Path, default=Path('data/structure_reference/boltz_full49_train_msa_v1'))
    p.add_argument('--mmseqs', type=Path, default=Path('/home/leechuck/.local/bin/mmseqs-avx2'))
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    if frozen.sha(a.plan) != PLAN_SHA or frozen.sha(frozen.__file__) != FROZEN_HELPER_SHA:
        raise ValueError('Prospective plan or frozen alignment helpers changed')
    if a.output.exists() or a.output.is_absolute():
        raise ValueError('Use a new project-relative output path')
    plan = json.loads(a.plan.read_text())
    donor_prepared = Path(plan['donor_prepared_manifest'])
    if frozen.sha(donor_prepared) != plan['donor_prepared_sha256']:
        raise ValueError('Donor source preparation changed')
    d = json.loads(donor_prepared.read_text())
    if d['pairs_sha256'] != frozen.PAIRS_SHA or d['split_manifest_sha256'] != frozen.SPLIT_SHA or d['policy'] != frozen.POLICY:
        raise ValueError('Donor split/source/policy changed')
    for name, digest in d['files'].items():
        if Path(name).name != name or frozen.sha(donor_prepared.parent / name) != digest:
            raise ValueError('Donor artifact changed')
    donors = json.loads((donor_prepared.parent / 'donor_index.json').read_text())
    assert len(donors) == 988 and sum(len(v['source_train_pairs']) for v in donors.values()) == 990
    if any(row['split'] != 'train' for v in donors.values() for row in v['source_train_pairs']):
        raise ValueError('Nontraining donor provenance')
    manifest_path = Path(plan['cohort_manifest'])
    if frozen.sha(manifest_path) != plan['cohort_manifest_sha256']:
        raise ValueError('Frozen query cohort changed')
    cohort = json.loads(manifest_path.read_text())['cases']
    assert len(cohort) == 49 and len({c['case_id'] for c in cohort}) == 49
    expected = [{k: c[k] for k in ('case_id', 'split', 'pair_id', 'input_sha256')} for c in cohort]
    if expected != plan['cases']:
        raise ValueError('Prospective case inventory differs')
    inputs = {}
    for case in cohort:
        path = manifest_path.parent / case['input_path']
        if frozen.sha(path) != case['input_sha256']:
            raise ValueError('Frozen native protein/RNA input changed')
        payload = json.loads(path.read_text())
        query = payload['sequences'][0]['protein']['sequence']
        assert payload['sequences'][0]['protein']['msa'] == 'empty'
        assert frozen.seqsha(query) == case['rt_sha256']
        if (case['split'] == 'train') != (case['rt_sha256'] in donors):
            raise ValueError('Unexpected exact TRAIN/validation query-donor overlap')
        inputs[case['case_id']] = payload
    a.output.mkdir(parents=True)
    queries = a.output / 'queries.fasta'
    queries.write_text(''.join('>' + c['case_id'] + '\n' + inputs[c['case_id']]['sequences'][0]['protein']['sequence'] + '\n' for c in cohort))
    donor_fasta = donor_prepared.parent / 'donors.fasta'
    alignment_tsv = a.output / 'alignments.tsv'
    # Same donor database/thresholds/backtrace settings as calibration, with49 queries.
    command = [str(a.mmseqs), 'easy-search', str(queries), str(donor_fasta), str(alignment_tsv), str(a.output / 'mmseqs_work'), '--threads', str(a.threads), '--prefilter-mode', '2', '--search-type', '1', '--alignment-mode', '3', '-a', '1', '--num-iterations', '1', '--min-seq-id', '0', '-e', '0.001', '-c', '0.5', '--cov-mode', '2', '--max-seqs', '988', '--max-accept', '988', '--max-rejected', '988', '--format-output', ','.join(frozen.FIELDS), '--remove-tmp-files', '1']
    receipt = {'status': 'running', 'plan_sha256': PLAN_SHA, 'helper_sha256': FROZEN_HELPER_SHA, 'script_sha256': frozen.sha(__file__), 'command': command, 'binary_sha256': frozen.sha(a.mmseqs), 'version': subprocess.check_output([str(a.mmseqs), 'version'], text=True).strip(), 'donor_database_sha256': frozen.sha(donor_fasta), 'query_fasta_sha256': frozen.sha(queries)}
    frozen.write(a.output / 'execution.json', receipt)
    try:
        with (a.output / 'mmseqs.log').open('w') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        hits = defaultdict(list)
        for line in alignment_tsv.read_text().splitlines():
            parts = line.split('\t')
            if len(parts) != len(frozen.FIELDS):
                raise ValueError('Wrong native alignment columns')
            hit = dict(zip(frozen.FIELDS, parts))
            if hit['query'] not in inputs:
                raise ValueError('Unplanned query returned')
            hits[hit['query']].append(hit)
        records = []
        for case in cohort:
            cid = case['case_id'];payload = inputs[cid]
            query = payload['sequences'][0]['protein']['sequence']
            accepted = build_case(query, donors, hits[cid])
            folder = a.output / 'cases' / cid;folder.mkdir(parents=True)
            (folder / 'protein.a3m').write_text('>query\n' + query + '\n' + ''.join('>rt_' + r['rt_sha256'] + '\n' + r['a3m'] + '\n' for r in accepted))
            if cid == 'train_a9d3ec82f5a81610' and frozen.sha(folder / 'protein.a3m') != '63d4d94fd7a2bd835ff66718bb6a6a6ae2af9343f01c8bbb0ab089da3da09893':
                raise ValueError('Batched calibration A3M differs; do not reuse or redraw pilot without review')
            frozen.write(folder / 'aligned_donors.json', accepted)
            payload['sequences'][0]['protein']['msa'] = str(folder / 'protein.a3m')
            frozen.write(folder / 'native_input.yaml', payload)
            depth = frozen.depth_statistics([query] + [r['a3m'] for r in accepted])
            record = {**case, 'condition': plan['condition'], 'source_input_sha256': case['input_sha256'], 'input_path': str((folder / 'native_input.yaml').relative_to(a.output)), 'input_sha256': frozen.sha(folder / 'native_input.yaml'), 'A3M_sha256': frozen.sha(folder / 'protein.a3m'), 'aligned_donors_sha256': frozen.sha(folder / 'aligned_donors.json'), 'depth': depth, 'shallow_query_only': len(accepted) == 0, 'validation_query_not_in_donors': case['split'] != 'validation' or case['rt_sha256'] not in donors}
            if cid == 'train_a9d3ec82f5a81610':
                record['existing_calibration_prediction_reuse'] = {'original_GPU_job': 56955285, 'original_output': 'outputs/joint-boltz-training-msa-v1', 'A3M_byte_identity_verified': True, 'native_feature_equivalence_still_required': True, 'second_prediction_draw_allowed': False}
            records.append(record)
            frozen.write(a.output / 'progress.json', {'planned_cases': 49, 'prepared_cases': len(records), 'cases': records})
        receipt.update(status='completed', alignment_tsv_sha256=frozen.sha(alignment_tsv), n_cases=len(records))
        frozen.write(a.output / 'manifest.json', {'plan_sha256': PLAN_SHA, 'source_cohort_sha256': plan['cohort_manifest_sha256'], 'donor_prepared_sha256': plan['donor_prepared_sha256'], 'donor_database_sha256': frozen.sha(donor_fasta), 'policy': frozen.POLICY, 'cases': records, 'all49_retained': len(records) == 49, 'prediction_performed': False, 'native_Boltz_preprocessing_performed': False})
    except BaseException as exc:
        receipt.update(status='failed', error=repr(exc))
        raise
    finally:
        frozen.write(a.output / 'execution.json', receipt)


if __name__ == '__main__':
    main()
