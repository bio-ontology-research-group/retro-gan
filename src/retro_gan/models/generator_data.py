"""Auditable CPU preparation for conditional RNA-region models."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from retro_gan.evaluation.splits import audit_split, components, digest

RNA_ENCODING = str.maketrans('ACGU', 'bjzu')
RNA_DECODING = str.maketrans('bjzuBJZU', 'ACGUACGU')


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def fresh_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError('Output is nonempty; preserve prior run and choose a new output')
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def verify_checkpoint(path):
    path = Path(path)
    manifest = json.loads((path / 'provenance.json').read_text())
    if manifest['revision'] != '0d8670c0b182dde128ba734dd19abc7957479b57':
        raise ValueError('Unreviewed RNAtranslator revision')
    expected_weight = 'b88ee67eb582db1b87c9dd41c7df69af5c4868a6f9b36f2048c9444cd361ac9c'
    found = False
    for item in manifest['files']:
        if Path(item['file']).is_absolute() or '..' in Path(item['file']).parts:
            raise ValueError('Unsafe checkpoint manifest path')
        actual = file_sha(path / item['file'])
        if actual != item['sha256']:
            raise ValueError('Checkpoint/tokenizer checksum failure: ' + item['file'])
        if item['file'] == 'model.safetensors':
            found = actual == expected_weight
    if not found:
        raise ValueError('Reviewed checkpoint weight missing')
    return manifest


def decode_rna(text):
    return text.replace(' ', '').translate(RNA_DECODING)


def read_assigned_pairs(pairs, assignments, allow_region=False, allow_exact_only=False):
    rows = read_jsonl(pairs)
    try:
        root_manifest = json.loads(Path(assignments).read_text())
    except json.JSONDecodeError:
        root_manifest = None
    if isinstance(root_manifest, dict) and 'assignments' in root_manifest:
        if not allow_exact_only and root_manifest.get('status') != 'frozen':
            raise ValueError('Model runs require an explicitly frozen split manifest')
        if root_manifest.get('pairs_sha256') != file_sha(pairs):
            raise ValueError('Frozen split manifest pair-file checksum mismatch')
        assignment_rows = [{'pair_id': key, **value} for key, value in root_manifest['assignments'].items()]
    else:
        if not allow_exact_only:
            raise ValueError('A hash-bound frozen split manifest is required outside exact-only development')
        assignment_rows = read_jsonl(assignments)
    mapping = {r['pair_id']: r for r in assignment_rows}
    if len(mapping) != len(assignment_rows):
        raise ValueError('Duplicate split assignment')
    ids = [r['pair_id'] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(mapping):
        raise ValueError('Pairs and split assignments must have identical unique pair IDs')
    for r in rows:
        if not allow_region and (r.get('full_length_known') is not True or r.get('rna_scope') == 'cm_matched_region'):
            raise ValueError('Explicit --allow-inferred-regions required for inferred/partial context')
        if r.get('evidence_type') != 'genomic_association':
            raise ValueError('Generator preparation accepts genomic associations only; keep assay endpoints separate')
        if not r['rt_sequence'] or set(r['rt_sequence']) - set('ACDEFGHIKLMNPQRSTVWY'):
            raise ValueError('Unsupported RT alphabet: ' + r['pair_id'])
        if not r['rna_sequence'] or set(r['rna_sequence']) - set('ACGU'):
            raise ValueError('Unsupported RNA alphabet: ' + r['pair_id'])
        r['split'] = mapping[r['pair_id']]['split']
        assignment = mapping[r['pair_id']]
        for field in ('rt_cluster', 'rna_cluster', 'locus_cluster', 'evaluation_group', 'component_id'):
            if assignment.get(field):
                if r.get(field) and r[field] != assignment[field]:
                    raise ValueError('Frozen cluster/group metadata mismatch: ' + field)
                r[field] = assignment[field]
        if r.get('component_id'):
            if r.get('evaluation_group') and r['evaluation_group'] != r['component_id']:
                raise ValueError('Conflicting frozen component identifiers')
            r['evaluation_group'] = r['component_id']
        if not allow_exact_only and not all(r.get(k) for k in ('rt_cluster', 'rna_cluster', 'evaluation_group')):
            raise ValueError('Frozen RT/RNA homology clusters and evaluation_group required')
        for field, seq in [('rt_sha256', r['rt_sequence']), ('rna_sha256', r['rna_sequence'])]:
            expected = digest(seq)
            if r.get(field, expected) != expected or mapping[r['pair_id']].get(field, expected) != expected:
                raise ValueError('Pair/split sequence checksum mismatch')
            r[field] = expected
    audit_split(rows, [r['split'] for r in rows])
    group_splits = {}
    for group in components(rows):
        existing = {rows[i]['evaluation_group'] for i in group if rows[i].get('evaluation_group')}
        if len(existing) > 1:
            raise ValueError('Connected partners have conflicting frozen evaluation groups')
        group_id = next(iter(existing)) if existing else 'exact_only:' + digest('|'.join(sorted(rows[i]['pair_id'] for i in group)))
        for i in group:
            rows[i]['evaluation_group'] = group_id
            if group_id in group_splits and group_splits[group_id] != rows[i]['split']:
                raise ValueError('Frozen evaluation group crosses splits')
            group_splits[group_id] = rows[i]['split']
    if set(r['split'] for r in rows) != {'train', 'validation', 'test'}:
        raise ValueError('All three frozen splits required')
    # Repeated publications/loci of an exact pair are provenance, not extra weight.
    unique = defaultdict(list)
    for row in rows:
        unique[row['rt_sha256'], row['rna_sha256']].append(row)
    result = []
    for records in unique.values():
        records.sort(key=lambda r: r['pair_id'])
        row = dict(records[0])
        row['source_pair_ids'] = sorted({i for r in records for i in r.get('source_pair_ids', [r['pair_id']])})
        row['model_weight'] = 1
        row['source_provenance'] = [p for r in records for p in r.get('source_provenance',
            [{'pair_id': r['pair_id'], 'source_release': r.get('source_release'), 'provenance': r.get('provenance', [])}])]
        row['source_locus_clusters'] = sorted({v for r in records for v in r.get('source_locus_clusters', [r.get('locus_cluster')]) if v})
        for field in ('rt_cluster', 'rna_cluster', 'evaluation_group'):
            if len({r.get(field) for r in records}) > 1:
                raise ValueError('Exact-pair duplicates have conflicting frozen metadata: ' + field)
        row['locus_cluster'] = row['evaluation_group']
        for field in ('rna_family', 'rt_family_id', 'rt_clade'):
            values = sorted({str(v) for r in records for v in ([r[field]] if r.get(field) else r.get(field + '_annotations', []))})
            row[field + '_annotations'] = values
            row[field] = values[0] if len(values) == 1 else None
        result.append(row)
    return result


def family_representatives(rows):
    groups = defaultdict(Counter)
    for r in rows:
        if r['split'] == 'train' and r.get('rna_family'):
            groups[str(r['rna_family'])][r['rt_sequence']] += 1
    return {family: sorted(counts, key=lambda seq: (-counts[seq], digest(seq)))[0]
            for family, counts in groups.items()}


def shuffled_partners(rows, seed=17):
    """Unknown alternative partners within the same split/family, never known positives."""
    rng = random.Random(seed)
    candidates, positives = defaultdict(set), defaultdict(set)
    for r in rows:
        positives[r['rna_sequence']].add(r['rt_sequence'])
        if r.get('rna_family'):
            candidates[r['split'], str(r['rna_family'])].add(r['rt_sequence'])
    result = {}
    for r in sorted(rows, key=lambda x: x['pair_id']):
        alternatives = sorted(candidates[r['split'], str(r.get('rna_family'))] - positives[r['rna_sequence']])
        result[r['pair_id']] = rng.choice(alternatives) if alternatives else None
    return result


def load_prepared(path):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text())
    if file_sha(path / 'tokens.jsonl') != manifest['tokens_sha256']:
        raise ValueError('Prepared tokens changed')
    return read_jsonl(path / 'tokens.jsonl'), manifest
