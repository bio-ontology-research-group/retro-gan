"""Import the public 105-retron table as reserved external-source material.

Native putative RNAs and engineered RFP repair-template RNAs stay separate.
The table supplies sequences, not a measured binding/partner-swap matrix.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from .candidate_pairs import file_hash, stable_id
from .schema import normalize_sequence, sequence_hash, validate_record, write_jsonl

SOURCE_SHA256 = 'd68366970378c05b5af9b00be886d76224a196a29b77171303f9353457cf4e62'
SOURCE_URL = 'https://static-content.springer.com/esm/art%3A10.1038%2Fs41587-025-02879-3/MediaObjects/41587_2025_2879_MOESM3_ESM.csv'


def import_rows(rows, provenance):
    native, engineered, rejected, seen = [], [], [], set()
    for number, row in enumerate(rows, 2):
        identifier = (row.get('I.D.') or '').strip()
        if not identifier or not identifier.startswith('NRT-'):
            rejected.append({'csv_line': number, 'reason': 'empty_or_nondata_row', 'source_row': row})
            continue
        if identifier in seen:
            raise ValueError('duplicate source retron identifier')
        seen.add(identifier)
        protein = normalize_sequence(row.get('Reverse Transcriptase (RT) sequence'), 'protein')
        rna = normalize_sequence(row.get('Putative native msr-msd'), 'rna')
        engineered_columns = [key for key in row if key.startswith('msr-msd with a 81nt RFP repair template')]
        if len(engineered_columns) != 1 or protein is None or rna is None:
            raise ValueError('source row lacks an explicit RT/native RNA/engineered column')
        engineered_rna = normalize_sequence(row[engineered_columns[0]], 'rna')
        common = {
            'schema_version': 1, 'source_release': 'Buffington_2025_NatBiotechnol_SupplementaryTable1',
            'source_record_id': identifier, 'source_url': SOURCE_URL, 'source_csv_line': number,
            'reported_locus_identifier': row['Accession Number'], 'organism': row['Organism'],
            'retron_name': row['Retron I.D.'], 'rt_sequence': protein, 'rt_sha256': sequence_hash(protein),
            'protein_scope': 'published_rt_sequence_unverified_completeness', 'full_length_known': False,
            'protein_completeness_evidence': 'explicit_published_RT_sequence_not_accession_confirmation',
            'rt_clade': None, 'rt_family_id': None, 'rna_family': None,
            'rt_cluster': None, 'rna_cluster': None, 'locus_cluster': stable_id('reported_locus', row['Accession Number']),
            'split': None, 'benchmark_role': 'reserved_external_source',
            'assay_endpoint': None, 'assay_context': None, 'measurement': None,
            'binding_label': None, 'alternative_partner_status': 'unmeasured', 'provenance': provenance,
        }
        record = {**common, 'pair_id': stable_id('buffington_native', identifier),
                  'rna_sequence': rna, 'rna_sha256': sequence_hash(rna), 'rna_scope': 'putative_native_msr_msd',
                  'boundary_confidence': 'putative_native_sequence_as_published', 'complete_transcript_boundaries': False,
                  'evidence_type': 'genomic_association',
                  'pairing_evidence': 'published_putative_native_RNA_and_RT_in_same_retron_table_row'}
        native.append(validate_record(record, require_pair=True))
        if engineered_rna:
            engineered.append(validate_record({**common, 'pair_id': stable_id('buffington_engineered', identifier),
                'rna_sequence': engineered_rna, 'rna_sha256': sequence_hash(engineered_rna),
                'rna_scope': 'engineered_msr_msd_with_81nt_RFP_repair_template',
                'evidence_type': 'candidate_locus', 'pairing_evidence': 'engineered_construct_sequence_listed_with_RT_no_per_pair_measurement_in_table',
                'native_reference_pair_id': record['pair_id']}, require_pair=True))
    return native, engineered, rejected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/raw/buffington_exchange/41587_2025_2879_MOESM3_ESM.csv'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if file_hash(args.source) != SOURCE_SHA256:
        raise ValueError('source CSV differs from reviewed published supplement')
    with args.source.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    provenance = [{'url': SOURCE_URL, 'sha256': SOURCE_SHA256, 'path': str(args.source)}]
    native, engineered, rejected = import_rows(rows, provenance)
    args.output.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output / 'native_reserved.jsonl', native)
    write_jsonl(args.output / 'engineered_separate.jsonl', engineered)
    write_jsonl(args.output / 'rejected_rows.jsonl', rejected)
    summary = {'source_rows': len(rows), 'native_pairs': len(native), 'engineered_pairs': len(engineered),
               'excluded_rows': len(rejected), 'native_unique_RT': len({r['rt_sha256'] for r in native}),
               'native_unique_RNA': len({r['rna_sha256'] for r in native}),
               'benchmark_role': 'reserved_external_source_pending_overlap_audit',
               'boundary_scope': 'putative native msr-msd, not confirmed transcript completeness',
               'source_provenance': provenance}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
