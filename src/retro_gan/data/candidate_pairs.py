"""Audit inferred native associations; never convert proximity to measured binding.

All reported regions are retained. The strict export is a prespecified weak-label
subset with complete predicted CDSs and CM regions, not complete transcripts.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

from .schema import normalize_sequence, read_jsonl, sequence_hash, validate_record, write_jsonl
from .padloc import reverse_complement


POLICY = {'rt_min_score': 160.0, 'rt_max_evalue': 1e-10,
          'rna_max_evalue': 1e-5, 'rna_min_model_coverage': .8,
          'max_intergenic_gap_nt': 2000, 'competing_rna_max_evalue': .01,
          'require_clean_predicted_cds': True, 'require_unambiguous_observed_proximity': True}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def stable_id(prefix, value):
    return prefix + ':' + hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:24]


def model_lengths(bundle):
    lengths = {}
    for block in Path(bundle).read_text().split('INFERNAL1/')[1:]:
        header = block.split('//', 1)[0]
        values = {line.split()[0]: line.split()[1:] for line in header.splitlines()
                  if line.strip() and line.split()[0] in ('NAME', 'CLEN')}
        name, length = values['NAME'][0], int(values['CLEN'][0])
        if name in lengths or length < 1:
            raise ValueError('invalid or duplicate covariance-model header')
        lengths[name] = length
    return lengths


def region_key(hit):
    return (hit['genome_id'], hit['contig_id'], hit['rna_genomic_start_1based'],
            hit['rna_genomic_end_1based_inclusive'], hit['rna_genomic_strand'])


def overlapping_regions(keys):
    """Group all overlapping intervals; retain each original region's sequence."""
    by_contig = defaultdict(list)
    for key in keys:
        by_contig[key[0], key[1], key[4]].append(key)
    groups = {}
    for intervals in by_contig.values():
        block, right = [], -1
        for key in sorted(intervals, key=lambda k: (k[2], k[3])):
            if block and key[2] > right:
                group = stable_id('rna_overlap', block)
                groups.update({member: group for member in block})
                block = []
            block.append(key)
            right = max(right, key[3])
        if block:
            group = stable_id('rna_overlap', block)
            groups.update({member: group for member in block})
    return groups


def distance(start, end, other_start, other_end):
    return max(start - other_end - 1, other_start - end - 1, 0)


def finite(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('nonfinite annotation statistic')
    return result


def context_rna(locus, key):
    """Recover the hit independently from genomic coordinates and RT orientation."""
    lo, hi = locus['context_start_1based'], locus['context_end_1based_inclusive']
    context = locus['context_dna_rt_oriented']
    if len(context) != hi - lo + 1 or not lo <= key[2] <= key[3] <= hi:
        raise ValueError('RNA interval outside valid context coordinates')
    reverse = locus['context_reverse_complemented']
    if reverse != (locus['strand'] == '-'):
        raise ValueError('RT context orientation conflicts with locus strand')
    start, end = (hi - key[3], hi - key[2] + 1) if reverse else (key[2] - lo, key[3] - lo + 1)
    dna = context[start:end]
    if key[4] != locus['strand']:
        dna = reverse_complement(dna)
    return normalize_sequence(dna, 'rna')


def audit_pairs(mapping, hits, rt_hits, lengths, provenance, policy=None):
    policy = dict(POLICY if policy is None else policy)
    rt_by_gene, strong_rts = {}, defaultdict(list)
    for target, locus in mapping.items():
        match = rt_hits.get(target)
        strong = bool(match and finite(match['full_sequence_score']) >= policy['rt_min_score']
                      and 0 <= finite(match['full_sequence_evalue']) <= policy['rt_max_evalue'])
        rt_by_gene[locus['gene_uid']] = (target, locus, match, strong)
        if strong:
            strong_rts[locus['genome_id'], locus['contig_id']].append(locus)

    grouped, region_sequences, region_models, competing_keys = defaultdict(list), {}, defaultdict(set), set()
    for hit in hits:
        target = hit['target_id']
        if target not in mapping or hit['gene_uid'] != mapping[target]['gene_uid']:
            raise ValueError('RNA context does not match its RT locus')
        locus = mapping[target]
        if hit['genome_id'] != locus['genome_id'] or hit['contig_id'] != locus['contig_id']:
            raise ValueError('RNA genomic identity disagrees with its context')
        key = region_key(hit)
        sequence = normalize_sequence(hit['rna_segment_sequence'], 'rna')
        if sequence is None or len(sequence) != key[3] - key[2] + 1:
            raise ValueError('RNA genomic interval and sequence length disagree')
        if key in region_sequences and region_sequences[key] != sequence:
            raise ValueError('same genomic RNA interval has conflicting sequences')
        if sequence != context_rna(locus, key):
            raise ValueError('reported RNA segment differs from oriented genomic context')
        same_strand = key[4] == locus['strand']
        overlaps = not (key[3] < locus['start_bp'] or key[2] > locus['end_bp'])
        if hit['same_strand_as_candidate_rt'] != same_strand or hit['overlaps_candidate_rt_cds'] != overlaps:
            raise ValueError('reported RNA geometry conflicts with genomic coordinates')
        region_sequences[key] = sequence
        if hit['cm_query_name'] not in lengths:
            raise ValueError('unknown RNA covariance model')
        coverage = (int(hit['model_to']) - int(hit['model_from']) + 1) / lengths[hit['cm_query_name']]
        if not 0 < coverage <= 1:
            raise ValueError('RNA model coordinates exceed model length')
        evalue = finite(hit['evalue'])
        if evalue < 0:
            raise ValueError('negative RNA E-value')
        annotated = {**hit, 'model_coverage': coverage}
        grouped[locus['gene_uid'], key].append(annotated)
        if hit['infernal_included']:
            region_models[key].add(hit['cm_query_name'])
        gap = distance(key[2], key[3], locus['start_bp'], locus['end_bp'])
        geometry = (hit['same_strand_as_candidate_rt'] and not hit['overlaps_candidate_rt_cds']
                    and hit['truncation'] == 'no' and gap <= policy['max_intergenic_gap_nt'])
        if geometry and hit['infernal_included'] and evalue <= policy['competing_rna_max_evalue']:
            competing_keys.add((locus['gene_uid'], key))

    # Overlap identities also include questionable hits, but ambiguity is based
    # on included hits so a weak, overlapping model does not force exclusion.
    overlap = overlapping_regions(region_sequences)
    included_overlap_keys = defaultdict(set)
    for key in region_sequences:
        if region_models[key]:
            included_overlap_keys[overlap[key]].add(key)
    alternatives = defaultdict(set)
    for gene, key in competing_keys:
        alternatives[gene].add(overlap[key])

    records = []
    for (gene, key), support in sorted(grouped.items()):
        target, locus, rt_match, strong = rt_by_gene[gene]
        # Representative statistics only; every supporting model and boundary
        # remains in the output. Conflicting family labels remain unknown.
        support.sort(key=lambda h: (h['evalue'], -h['bit_score'], h['cm_query_name'], h['hit_id']))
        best = support[0]
        families = sorted(region_models[key])
        gap = distance(key[2], key[3], locus['start_bp'], locus['end_bp'])
        neighbors = sorted({other['gene_uid'] for other in strong_rts[key[0], key[1]]
                            if distance(key[2], key[3], other['start_bp'], other['end_bp']) <= policy['max_intergenic_gap_nt']})
        reasons = []
        if not strong: reasons.append('exact_rt_below_threshold_or_missing')
        if not any(h['infernal_included'] and h['evalue'] <= policy['rna_max_evalue']
                   and h['model_coverage'] >= policy['rna_min_model_coverage'] for h in support):
            reasons.append('RNA_significance_or_model_coverage')
        if any(h['truncation'] != 'no' for h in support if h['infernal_included']): reasons.append('RNA_truncation')
        if key[4] != locus['strand']: reasons.append('opposite_strand')
        if not (key[3] < locus['start_bp'] or key[2] > locus['end_bp']): reasons.append('RNA_overlaps_RT_CDS')
        if gap > policy['max_intergenic_gap_nt']: reasons.append('RNA_RT_gap')
        if len(families) != 1: reasons.append('RNA_model_assignment_ambiguous_or_unincluded')
        if len(included_overlap_keys[overlap[key]]) > 1: reasons.append('RNA_boundaries_ambiguous')
        if len(alternatives[gene]) != 1: reasons.append('multiple_or_no_plausible_RNA_regions')
        if neighbors != [gene]: reasons.append('multiple_or_no_observed_nearby_RTs')
        flags = list(locus.get('translation_flags', []))
        protein_raw = locus.get('protein_sequence_from_cds')
        if flags or not protein_raw or set(protein_raw) - set('ACDEFGHIKLMNPQRSTVWY'):
            reasons.append('predicted_CDS_QC')
        if set(region_sequences[key]) - set('ACGU'): reasons.append('ambiguous_RNA_nucleotides')
        try:
            protein = normalize_sequence(protein_raw, 'protein')
        except ValueError:
            protein = None
        eligible = not reasons
        region_id = stable_id('rna_locus', key)
        identity = [gene, region_id]
        record = {
            'schema_version': 1, 'pair_id': stable_id('spire_inferred', identity),
            'source_release': 'SPIRE_v1_retron_locus_inference', 'source_record_id': ':'.join(identity),
            'source_url': 'https://spire.embl.de/', 'genome_id': key[0], 'contig_id': key[1],
            'gene_uid': gene, 'rt_sequence': protein, 'rna_sequence': region_sequences[key],
            'rt_sha256': sequence_hash(protein), 'rna_sha256': sequence_hash(region_sequences[key]),
            'protein_scope': 'predicted_complete_cds' if 'predicted_CDS_QC' not in reasons else 'predicted_cds_qc_flagged',
            'full_length_known': False, 'protein_completeness_evidence': 'predicted_CDS_start_stop_and_translation_QC_not_accession_confirmation',
            'translation_flags': flags, 'rna_scope': 'cm_matched_region', 'complete_transcript_boundaries': False,
            'evidence_type': 'genomic_association' if eligible else 'candidate_locus',
            'pairing_evidence': 'inferred_proximity_of_independently_scored_RT_and_CM_RNA_not_measured_binding',
            'confidence_tier': 'strict_inferred_proximity' if eligible else 'retained_candidate',
            'native_association_training_eligible': eligible, 'strict_exclusion_reasons': sorted(reasons),
            'rna_family': families[0] if len(families) == 1 else None, 'rna_family_candidates': families,
            'rt_clade': None, 'rt_family_id': locus['fam_id'],
            'rt_coordinates': {'start': locus['start_bp'], 'end': locus['end_bp'], 'strand': locus['strand'], 'convention': '1based_inclusive'},
            'rna_coordinates': {'start': key[2], 'end': key[3], 'strand': key[4], 'convention': '1based_inclusive'},
            'rna_locus_id': region_id, 'rna_overlap_group': overlap[key],
            'locus_cluster': stable_id('genome', key[0]), 'rt_cluster': None, 'rna_cluster': None, 'split': None,
            'intergenic_gap_nt': gap, 'observed_nearby_rt_gene_uids': neighbors,
            'nearby_rt_inventory_complete': False, 'plausible_RNA_region_groups': sorted(alternatives[gene]),
            'supporting_hits': support, 'exact_rt_annotation': rt_match,
            'binding_label': None, 'assay_endpoint': None, 'assay_context': None, 'measurement': None,
            'alternative_partner_status': 'unmeasured', 'provenance': provenance,
            'source_archive': locus.get('source_archive'), 'source_member': locus.get('source_member'),
            'source_member_sha256': locus.get('source_member_sha256'),
        }
        records.append(validate_record(record, require_pair=eligible))
    summary = {'policy': policy, 'n_reported_hits': len(hits), 'n_deduplicated_candidate_edges': len(records),
               'n_genomic_RNA_regions': len(region_sequences), 'n_strict_pairs': sum(r['native_association_training_eligible'] for r in records),
               'strict_families': dict(Counter(r['rna_family'] for r in records if r['native_association_training_eligible'])),
               'exclusion_counts': dict(Counter(reason for r in records for reason in r['strict_exclusion_reasons'])),
               'interpretation': 'Prespecified inferred native associations; CM regions and predicted CDSs; incomplete nearby-RT inventory; no measured binding or complete RNA claim'}
    return records, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rna-run', type=Path, required=True)
    parser.add_argument('--rt-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    prepared = json.loads((args.rna_run / 'prepared.json').read_text())
    summary = json.loads((args.rna_run / 'summary.json').read_text())
    if not summary['search_execution_verified_by_this_process']:
        raise ValueError('requires completed, execution-verified CM search')
    for name, expected in prepared['prepared_file_sha256'].items():
        if file_hash(args.rna_run / name) != expected:
            raise ValueError('RNA prepared source changed: ' + name)
    if file_hash(args.rna_run / 'cmsearch.tbl') != summary['cm_tblout_sha256']:
        raise ValueError('RNA hit table changed')
    rt_summary = json.loads((args.rt_run / 'summary.json').read_text())
    if rt_summary['input_sha256'] != file_hash(args.rna_run / 'rt_locus_proteins.faa'):
        raise ValueError('exact RT search used different proteins')
    paths = [args.rna_run / name for name in ('summary.json', 'prepared.json', 'rna_region_hits.jsonl', 'cmsearch.tbl')]
    paths += [args.rt_run / name for name in ('rt_hits.tsv', 'summary.json')]
    provenance = [{'path': str(path), 'sha256': file_hash(path)} for path in paths]
    mapping = json.loads((args.rna_run / 'target_mapping.json').read_text())
    hits = list(read_jsonl(args.rna_run / 'rna_region_hits.jsonl'))
    if len(hits) != summary['n_reported_hits']:
        raise ValueError('RNA hit count differs from completed search summary')
    for hit in hits:
        if hit['provenance']['cm_tblout_sha256'] != summary['cm_tblout_sha256']:
            raise ValueError('RNA hit provenance refers to a different search')
        if hit['provenance']['context_sha256'] != sequence_hash(mapping[hit['target_id']]['context_dna_rt_oriented']):
            raise ValueError('RNA hit context hash disagrees with prepared context')
    rt_hits = {}
    with (args.rt_run / 'rt_hits.tsv').open() as handle:
        for row in csv.DictReader(handle, delimiter='\t'):
            if row['protein_id'] in rt_hits: raise ValueError('duplicate exact RT search target')
            rt_hits[row['protein_id']] = row
    records, result = audit_pairs(mapping, hits, rt_hits, model_lengths(args.rna_run / 'retron_models.cm'), provenance)
    args.output.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output / 'candidate_pairs.jsonl', records)
    write_jsonl(args.output / 'strict_pairs.jsonl', [r for r in records if r['native_association_training_eligible']])
    result['input_provenance'] = provenance
    (args.output / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
