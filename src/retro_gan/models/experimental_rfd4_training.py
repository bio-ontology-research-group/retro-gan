"""Separate exposed-fragment evidence adapter; the catalog training gate is unchanged."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from . import joint_rfd4_training as engine
from .joint_diffusion import file_sha, fresh, write_json
from .joint_rfd4 import verify_release

STUDY = 'experimental_fragments_v1'
ENGINE_SHA = '218e8306136b25c08b85ff47d1b29ebf426fea6ead673919f4598d777505ae60'
OPTIONAL_TERMINAL_ATOMS = {'OXT', 'OP3'}
ASSIGNMENTS = {'Ec83_development': 'train', 'Eco7_Ec78': 'train',
               'ATPase_associated_IA': 'train', 'Kva2_IX': 'validation', 'Eco8': 'evaluation'}


def read(path):
    return json.loads(Path(path).read_text())


def checked(ref):
    path = Path(ref['path'])
    if not path.is_file() or path.is_symlink() or file_sha(path) != ref['sha256']:
        raise ValueError('Changed experimental evidence: ' + str(path))
    return path


def reference(path):
    return {'path': str(path), 'sha256': file_sha(path)}


def validate_inventory(manifest, protocol):
    if (manifest.get('study_id') != STUDY or protocol.get('study_id') != STUDY
            or manifest.get('status') != 'observed_atom_inventory_complete_native_gate_pending'
            or manifest.get('all_groups_previously_exposed') is not True
            or manifest.get('primary_catalog_protocol_unchanged') is not True
            or manifest.get('coordinates_imputed') is not False
            or manifest.get('qualified_teacher_labels_created') is not False
            or protocol.get('unseen_generalization_claim') is not False
            or protocol['partition']['assignments'] != ASSIGNMENTS):
        raise ValueError('Wrong supplementary study or evidence scope')
    cases = manifest['cases']
    if len(cases) != 5 or {c['case_id'] for c in cases} != set(ASSIGNMENTS):
        raise ValueError('Fixed five experimental groups required')
    groups = set()
    for case in cases:
        if any(k in case for k in ['filter_pass', 'pair_id', 'split']):
            raise ValueError('Experimental evidence must not impersonate catalog qualification')
        if (case['study_split'] != ASSIGNMENTS[case['case_id']]
                or case.get('evidence_type') != 'experimental_observed_fragment'
                or case.get('previously_exposed') is not True
                or case['evaluation_group'] in groups
                or case['missing_required_backbone_atoms']):
            raise ValueError('Experimental partition, group, or backbone differs')
        groups.add(case['evaluation_group'])
        chains = case['chains']
        if {(c['canonical_chain'], c['polymer']) for c in chains} != {('A', 'protein'), ('B', 'rna')}:
            raise ValueError('Exactly one canonical protein and RNA chain required')
        for chain in chains:
            positions = chain['source_positions']
            if (chain['length'] != len(chain['sequence']) or len(positions) != chain['length']
                    or positions != list(range(positions[0], positions[0] + len(positions)))
                    or chain['internal_gaps']):
                raise ValueError('Missing internal residues cannot be concatenated')
    if protocol['training_proposal']['learning_rate'] != 1e-5:
        raise ValueError('Supplementary learning rate changed')
    return cases


def verify_inventory_files(manifest):
    checked(manifest['source_transfer_manifest'])
    for case in manifest['cases']:
        checked(case['source_coordinate'])
        checked(case['source_observed_reference'])
        for ref in case['files'].values():
            checked(ref)


def atom_table(atoms):
    table = {}
    for atom in atoms:
        key = (str(atom.chain_id), int(atom.res_id), str(atom.atom_name))
        if key in table or float(atom.occupancy) <= 0:
            raise ValueError('Duplicate or unobserved native atom')
        table[key] = (str(atom.res_name), tuple(float(x) for x in atom.coord))
    return table


def verify_observed_atoms(actual, expected, *, allow_terminal_removal=False):
    """Only floating representation tolerance; no superposition or coordinate repair."""
    if set(actual) - set(expected):
        raise ValueError('Native processing invented atoms')
    removed = set(expected) - set(actual)
    if removed and (not allow_terminal_removal or any(k[2] not in OPTIONAL_TERMINAL_ATOMS for k in removed)):
        raise ValueError('Native processing removed observed nonterminal atoms')
    for key, (name, xyz) in actual.items():
        old_name, old_xyz = expected[key]
        if name != old_name or max(abs(a-b) for a, b in zip(xyz, old_xyz)) > 0.0011:
            raise ValueError('Native processing altered observed coordinates or identities')
    return sorted(removed)


def residue_completeness(residue_rows, vocabulary):
    """Use checkpoint polymer vocabulary; optional terminal atoms are not required."""
    missing = {}
    for row in residue_rows:
        key = (row['canonical_chain'], row['canonical_residue'])
        names = {name for name in vocabulary[row['residue_name']] if name and name != '-'}
        required = names - OPTIONAL_TERMINAL_ATOMS
        absent = required - set(row['atom_names'])
        if absent != set(row['missing_canonical_heavy_atoms']):
            raise ValueError('Inventory and native vocabulary disagree about missing atoms')
        if absent:
            missing[key] = sorted(absent)
    return missing


def apply_observed_supervision(batch, atoms, case, residue_rows):
    import numpy as np
    import torch
    from rfproteina.encoding import UNIFIED_ATOM37_ENCODING as encoding
    from rfproteina.model_masks import compute_flow_supervision_masks
    from rfproteina.datapipes.schema.proteina import TokenType

    missing = residue_completeness(residue_rows, encoding.token_atoms)
    insertion = batch.get('insertion_source_idx')
    if insertion is not None and not bool((insertion == -1).all()):
        raise ValueError('Unindexed insertion targets are not part of the fragment study')
    tokens = sorted(set(int(x) for x in atoms.token_id))
    if tokens != list(range(batch['padding_mask'].shape[1])):
        raise ValueError('Native featurization changed fragment token count')
    keys = []
    for index in tokens:
        part = atoms[atoms.token_id == index]
        key = (str(part.chain_id[0]), int(part.res_id[0]))
        keys.append(key)
        if len(set(zip(part.chain_id, part.res_id, part.res_name))) != 1:
            raise ValueError('Native token mixes residues')
        expected_type = TokenType.PROTEIN if key[0] == 'A' else TokenType.RNA
        if (int(batch['token_type'][0, index]) != expected_type
                or int(batch['residue_type'][0, index]) != encoding.token_to_idx[str(part.res_name[0])]):
            raise ValueError('Native token chemistry or sequence encoding differs')
        names = list(encoding.token_atoms[str(part.res_name[0])])
        expected_mask = torch.tensor([name in set(part.atom_name) and bool(name) for name in names], dtype=torch.bool)
        if not torch.equal(batch['atom37_mask'][0, index].cpu(), expected_mask):
            raise ValueError('Native atom37 mask differs from actual observed atoms')
        if not bool(batch['atom37_mask'][0, index, 1]):
            raise ValueError('Missing native reference atom cannot become a training label')
        if key in missing:
            batch['is_resolved_mask'][0, index] = False
    expected_keys = {(c['canonical_chain'], i) for c in case['chains'] for i in range(1, c['length']+1)}
    if set(keys) != expected_keys or len(keys) != len(expected_keys):
        raise ValueError('Native processing dropped or duplicated a fragment residue')
    if not torch.isfinite(batch['coords'][batch['atom37_mask']]).all():
        raise ValueError('Nonfinite observed coordinates')
    masks = compute_flow_supervision_masks(batch)
    expected = torch.tensor([[key not in missing for key in keys]], dtype=torch.bool)
    if set(masks) != {'bb_ca', 'local_latents'} or any(not torch.equal(v.cpu(), expected) for v in masks.values()):
        raise ValueError('Both native modalities must exclude every incomplete residue')
    counts = {}
    for chain in case['chains']:
        mask = np.array([k[0] == chain['canonical_chain'] for k in keys])
        total = int(mask.sum()); supervised = int(expected[0].numpy()[mask].sum())
        if total != chain['length'] or supervised <= 0:
            raise ValueError('Each polymer requires observed supervised residues')
        counts[chain['polymer']] = {'total': total, 'supervised': supervised, 'unsupervised': total-supervised}
    return {'counts': counts, 'missing_atoms': [{'chain': k[0], 'residue': k[1], 'atoms': v} for k,v in missing.items()],
            'scope': 'Partial observed residues remain AE context, excluded from native coordinate/latent/sequence supervision; absent slots remain masked.'}


def native_ae_and_loss_gate(model, batch):
    """Actual frozen AE and native loss checks; no denoiser or optimizer call."""
    import torch
    from rfproteina.model_masks import compute_flow_supervision_masks

    def encode(value):
        engine.seed_all(17)
        value = model.preprocess_batch_for_generation({k:v.clone() for k,v in value.items()})
        with torch.no_grad():
            encoded = model.autoencoder.encode(value)
        if any(not torch.isfinite(encoded[k]).all() for k in ['z_latent', 'mean', 'log_scale']):
            raise ValueError('Frozen AE produced nonfinite observed-fragment latents')
        return value, encoded

    clean, encoded = encode(batch)
    perturbed = {k:v.clone() for k,v in batch.items()}
    perturbed['coords'][~perturbed['atom37_mask']] = 777.0
    _, altered = encode(perturbed)
    if any(not torch.equal(encoded[k], altered[k]) for k in ['mean', 'log_scale', 'z_latent']):
        raise ValueError('Absent atom coordinates influenced the native AE target')
    clean['x_1'] = {'bb_ca': clean['coords_nm'][:, :, 1, :], 'local_latents': encoded['z_latent']}
    clean['x_0'] = {k:torch.zeros_like(v) for k,v in clean['x_1'].items()}
    clean['x_t'] = {k:v.clone() for k,v in clean['x_1'].items()}
    clean['t'] = {k:torch.full((1,), .5) for k in clean['x_1']}
    masks = compute_flow_supervision_masks(clean)
    outputs = {k:{'x_1':v.clone()} for k,v in clean['x_1'].items()}
    base = model.fm.compute_fm_loss(clean, outputs)
    negative = {k:{'x_1':v['x_1'].clone()} for k,v in outputs.items()}
    for mode, mask in masks.items():
        negative[mode]['x_1'][~mask] += 100.0
    excluded = model.fm.compute_fm_loss(clean, negative)
    positive = {k:{'x_1':v['x_1'].clone()} for k,v in outputs.items()}
    for mode, mask in masks.items():
        positive[mode]['x_1'][mask] += 1.0
    included = model.fm.compute_fm_loss(clean, positive)
    if set(base) != {'bb_ca', 'local_latents'} or any(not torch.equal(base[k], excluded[k]) for k in base):
        raise ValueError('Incomplete residues contribute to native modality loss')
    if any(not torch.isfinite(included[k]).all() or not bool((included[k] > base[k]).all()) for k in base):
        raise ValueError('Native loss lacks a positive supervised-residue control')
    # Exercise configured auxiliary paths too; insertion has no valid targets.
    n = batch['padding_mask'].shape[1]
    from rfproteina.encoding import UNIFIED_ATOM37_ENCODING as encoding
    outputs['sequence'] = {'logits': torch.zeros((1, n, len(encoding.token_to_idx)))}
    outputs['insertion'] = {'logits': torch.zeros((1, n, n))}
    negative['sequence'] = {'logits': outputs['sequence']['logits'].clone()}
    negative['sequence']['logits'][..., 0][~masks['local_latents']] = 100.0
    negative['insertion'] = {'logits': torch.full((1, n, n), 100.0)}
    auxiliary = model.fm.compute_aux_loss(clean, outputs)
    changed_auxiliary = model.fm.compute_aux_loss(clean, negative)
    if set(auxiliary) != set(changed_auxiliary) or any(not torch.equal(auxiliary[k], changed_auxiliary[k]) for k in auxiliary):
        raise ValueError('Incomplete residue outputs influenced native auxiliary losses')
    if 'insertion_prediction' in auxiliary and not bool((auxiliary['insertion_prediction'] == 0).all()):
        raise ValueError('Indexed fragments unexpectedly supervise insertion prediction')
    return {'status': 'actual_native_AE_and_modality_loss_gates_passed', 'AE_latent_shape': list(encoded['z_latent'].shape),
            'absent_slot_coordinate_invariance_exact': True, 'both_modality_excluded_output_invariance_exact': True,
            'both_modality_positive_controls': {k: float(included[k].mean()) for k in included},
            'auxiliary_excluded_output_invariance_exact': True,
            'native_auxiliary_terms': {k: float(v.mean()) for k,v in auxiliary.items()},
            'incomplete_residue_count': int((batch['padding_mask'] & ~batch['is_resolved_mask']).sum()),
            'denoiser_called': False, 'optimizer_called': False}


def prepare(args):
    import numpy as np
    import torch
    from atomworks.io import parse
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus
    from atomworks.io.utils.io_utils import to_cif_file
    from atomworks.ml.conditions import C_SEQ, C_CRD
    from rfproteina.datapipes.collate import collate_batch
    from rfproteina.datapipes.pipeline import build_design_validation_pipeline
    from rfproteina.inference_utils.datasets import DesignProblemDataset
    from rfproteina.proteina import Proteina
    from rfproteina.utils.parse_presets import ANNOTATED_CIF
    from .joint_rfd4_invariance import assert_free_conditions

    manifest_path = checked({'path': str(args.manifest), 'sha256': args.manifest_sha256})
    inventory = read(manifest_path); protocol_path = checked(inventory['protocol']); protocol = read(protocol_path)
    cases = validate_inventory(inventory, protocol); verify_inventory_files(inventory)
    if file_sha(engine.__file__) != ENGINE_SHA:
        raise ValueError('Shared training implementation changed')
    release = verify_release(args.source, args.bundle)
    import rfproteina
    if not Path(rfproteina.__file__).resolve().is_relative_to(args.source.resolve()):
        raise ValueError('Imported native source differs')
    if torch.cuda.is_available():
        raise ValueError('Experimental preparation is CPU-only')
    torch.set_num_threads(args.threads)
    out = fresh(args.output); records = []; evaluation = []
    started = {'study_id': STUDY, 'status': 'CPU_preparation_started', 'evidence_manifest': reference(manifest_path),
               'study_protocol': reference(protocol_path), 'implementation_sha256': file_sha(__file__)}
    write_json(out/'started.json', started)
    model = Proteina.from_pretrained(args.bundle, local_files_only=True, device='cpu', nn_overrides={'attention_type': 'torch'})
    model.eval(); model.requires_grad_(False)
    for case in cases:
        directory = out/case['case_id']; directory.mkdir()
        observed = [json.loads(line) for line in checked(case['files']['observed_atoms.jsonl']).read_text().splitlines() if line]
        expected = {(r['canonical_chain'],r['canonical_residue'],r['atom']):(r['residue'],tuple(r['xyz'])) for r in observed}
        if len(expected) != len(observed):
            raise ValueError('Duplicate observed atom evidence')
        atoms = as_atom_array_plus(parse(checked(case['files']['input.pdb']),
            config=ANNOTATED_CIF.replace(load_standard_annotations=False))['assemblies']['1'][0])
        verify_observed_atoms(atom_table(atoms), expected)
        for condition in [C_SEQ, C_CRD]:
            condition.set_annotation_from_ground_truth(atoms, np.zeros(len(atoms), dtype=bool))
        assert_free_conditions(atoms)
        to_cif_file(atoms, str(directory/'input.cif'), save_standard_annotations=True, chain_disambiguation='chain_iid')
        engine.seed_all(17)
        dataset = DesignProblemDataset(str(directory/'input.cif'), transform=build_design_validation_pipeline(metrics_tags=[]), num_replicates=1)
        sample = dataset[0]; native_atoms = sample['atom_array']; assert_free_conditions(native_atoms)
        removed = verify_observed_atoms(atom_table(native_atoms), expected, allow_terminal_removal=True)
        sequences = engine.structure_sequences(native_atoms)
        if sequences != {c['polymer']:c['sequence'] for c in case['chains']}:
            raise ValueError('Native featurization changed observed sequence')
        batch = collate_batch([sample], schema='rfproteina.datapipes.schema.proteina.ProteinaDataSample')
        batch = {k:v for k,v in batch.items() if isinstance(v, torch.Tensor)}
        residue_rows = [json.loads(line) for line in checked(case['files']['residue_mapping.jsonl']).read_text().splitlines() if line]
        supervision = apply_observed_supervision(batch, native_atoms, case, residue_rows)
        gate = native_ae_and_loss_gate(model, batch)
        torch.save(batch, directory/'batch.pt')
        record = {'case_id': case['case_id'], 'evaluation_group': case['evaluation_group'], 'split': case['study_split'],
                  'evidence_type': case['evidence_type'], 'previously_exposed': True,
                  'cache': str((directory/'batch.pt').relative_to(out)), 'cache_sha256': file_sha(directory/'batch.pt'),
                  'input_cif_sha256': file_sha(directory/'input.cif'), 'source_case': case,
                  'supervision': supervision, 'native_CPU_gate': gate, 'native_removed_terminal_atoms': removed}
        write_json(directory/'gate.json', record)
        (evaluation if case['study_split'] == 'evaluation' else records).append(record)
        print(json.dumps({'case_id': case['case_id'], 'status': gate['status'],
                          'supervision': supervision['counts']}), flush=True)
    result = {**started, 'status': 'experimental_observed_fragment_CPU_AE_gate_passed', 'release': release,
              'protocol': engine.PROTOCOL, 'engine_protocol_scope': 'Shared optimizer mechanics; this study permits only LR1e-5 and its own exposed experimental partitions.',
              'shared_engine_sha256': ENGINE_SHA, 'cases': records, 'evaluation_cases': evaluation,
              'all_groups_previously_exposed': True, 'primary_catalog_qualification_used': False,
              'optimizer_called': False, 'scientific_training_executed': False}
    validate_prepared(result, inventory, protocol)
    write_json(out/'manifest.json', result)


def validate_prepared(prepared, inventory, protocol):
    cases = validate_inventory(inventory, protocol)
    if (prepared.get('study_id') != STUDY or prepared.get('status') != 'experimental_observed_fragment_CPU_AE_gate_passed'
            or prepared.get('shared_engine_sha256') != ENGINE_SHA or prepared.get('protocol') != engine.PROTOCOL
            or prepared.get('primary_catalog_qualification_used') is not False
            or prepared.get('all_groups_previously_exposed') is not True):
        raise ValueError('Actual experimental native gate required')
    rows = prepared['cases'] + prepared['evaluation_cases']
    if len(rows) != 5 or len({r['case_id'] for r in rows}) != 5:
        raise ValueError('Prepared experimental denominator changed')
    original = {c['case_id']:c for c in cases}
    for row in rows:
        if row['source_case'] != original[row['case_id']] or row['split'] != ASSIGNMENTS[row['case_id']]:
            raise ValueError('Prepared experiment differs from observed evidence/split')
        if row['native_CPU_gate']['status'] != 'actual_native_AE_and_modality_loss_gates_passed':
            raise ValueError('Actual frozen AE gate missing')
    if Counter(r['split'] for r in prepared['cases']) != {'train':3,'validation':1}:
        raise ValueError('Evaluation group must never enter the shared training engine')
    if [r['case_id'] for r in prepared['evaluation_cases']] != ['Eco8']:
        raise ValueError('Separate evaluation group changed')


def train(args):
    manifest_path = checked({'path':str(args.prepared/'manifest.json'), 'sha256':args.prepared_sha256})
    prepared = read(manifest_path); inventory = read(checked(prepared['evidence_manifest']))
    protocol = read(checked(prepared['study_protocol'])); validate_prepared(prepared, inventory, protocol)
    if file_sha(__file__) != prepared['implementation_sha256'] or file_sha(engine.__file__) != ENGINE_SHA:
        raise ValueError('Experimental or shared trainer differs from CPU preparation')
    approval = read(checked({'path':str(args.parent_approval), 'sha256':args.parent_approval_sha256}))
    if (approval.get('status') != 'parent_approved_experimental_fragment_training'
            or approval.get('study_id') != STUDY or approval.get('prepared_manifest_sha256') != args.prepared_sha256
            or approval.get('implementation_sha256') != file_sha(__file__)
            or approval.get('max_updates_this_run') != args.max_updates
            or approval.get('baseline_execution_sha256') != file_sha(args.baseline_execution)):
        raise ValueError('Separate reviewed experimental training approval required')
    if args.lr != 1e-5 or (args.resume is None and args.max_updates != 25) or (args.resume is not None and args.max_updates != 200):
        raise ValueError('Only the first25-update trial and exact continuation to200 are declared')
    engine.train(args)
    receipt = read(args.output/'training.json')
    write_json(args.output/'experimental_training.json', {'study_id':STUDY,
        'evidence_scope':'Previously exposed observed RT and processed RNA fragments; not catalog pseudo-label adaptation or unseen generalization.',
        'parent_approval':reference(args.parent_approval), 'shared_training_receipt':reference(args.output/'training.json'),
        'prepared_manifest':reference(manifest_path), 'status':receipt['status'],
        'completed_updates':receipt['completed_updates'], 'selected_update':receipt['selected_update']})


def main():
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest='phase',required=True)
    p = sub.add_parser('prepare'); p.set_defaults(func=prepare)
    for name in ['source','bundle','manifest','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--manifest-sha256',required=True); p.add_argument('--threads',type=int,default=8)
    p = sub.add_parser('train'); p.set_defaults(func=train)
    for name in ['source','bundle','prepared','baseline-execution','output','parent-approval']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--prepared-sha256',required=True); p.add_argument('--parent-approval-sha256',required=True)
    p.add_argument('--lr',type=float,default=1e-5); p.add_argument('--max-updates',type=int,required=True)
    p.add_argument('--resume',type=Path); p.add_argument('--threads',type=int,default=8)
    args=parser.parse_args(); args.func(args)


if __name__ == '__main__':
    main()
