"""Reviewed downstream-only LigandMPNN contract shared by planning and execution."""

LIGANDMPNN_STAGE_POLICY = {'method': 'rfd3na_ligandmpnn',
 'role': 'Published protein-redesign stage after unchanged RFD3NA; not a new diffusion generator or '
         'exact retron-paper reproduction',
 'source_repository': 'https://github.com/dauparas/LigandMPNN',
 'source_revision': '26ec57ac976ade5379920dbd43c7f97a91cf82de',
 'checkpoint': 'ligandmpnn_v_32_010_25.pt',
 'checkpoint_sha256': '161cd264061fda9680cbb940255522ae42f2966c552d045d87913d9452a80970',
 'model_type': 'ligand_mpnn',
 'temperature': 0.1,
 'seed': 17,
 'batch_size': 1,
 'number_of_batches': 1,
 'joint_atom_context': 1,
 'independent_protein_atom_context': 0,
 'side_chain_context': 0,
 'pack_side_chains': 0,
 'joint_protein_redesigns': 32,
 'independent_protein_redesigns': 8,
 'reused_independent_RNA_components': 8,
 'new_RNA_generation': False,
 'selection_or_retries': False,
 'output_geometry': 'Redesigned protein backbone-only scaffold plus exactly unchanged full RNA '
                    'coordinates; original all-atom parent retained separately',
 'missing_parent_policy': 'Retain planned failed row; no replacement'}

WEIGHT_URL = 'https://files.ipd.uw.edu/pub/ligandmpnn/ligandmpnn_v_32_010_25.pt'
