"""CPU leakage audit of native RFD4 condition encoders, never a generation run."""
from __future__ import annotations
from pathlib import Path


def assert_free_conditions(atoms):
    import numpy as np
    from atomworks.ml.conditions import C_SEQ,C_CRD
    from rfproteina.conditions import C_CRDGRP,C_INTCRD,C_CENTROID,C_HOT,C_CATH,C_RAS,C_HB,C_SEC,C_NA_SS_STATE,SEQUENCE_PROBABILITY_CONDITIONS
    receipt={}
    for condition in [C_SEQ,C_CRD,C_CRDGRP,C_INTCRD,C_CENTROID,C_HOT,C_CATH,C_RAS,C_HB,C_SEC,C_NA_SS_STATE,*SEQUENCE_PROBABILITY_CONDITIONS]:
        actual=np.asarray(condition.annotation(atoms,default='generate'))
        default=np.asarray(condition.default_annotation(atoms))
        if not np.array_equal(actual,default,equal_nan=np.issubdtype(actual.dtype,np.inexact)):
            raise ValueError(f'Unexpected condition in full-noise joint input: {condition.name}')
        receipt[condition.name]={'equals_unconditioned_default':True,'shape':list(actual.shape)}
    return receipt


def audit_native_condition_encoding(model, original_cif: Path, alternate_cif: Path):
    """Same polymer layout, changed placeholder identities/coordinates, same visible inputs."""
    import torch
    import numpy as np
    import random
    from rfproteina.datapipes.pipeline import build_design_validation_pipeline
    from rfproteina.inference_utils.datasets import DesignProblemDataset
    from rfproteina.datapipes.collate import collate_batch
    batches=[];condition_audits=[]
    for path in [original_cif,alternate_cif]:
        np.random.seed(17);random.seed(17);torch.manual_seed(17)
        dataset=DesignProblemDataset(str(path),transform=build_design_validation_pipeline(metrics_tags=[]),num_replicates=1)
        sample=dataset[0]
        condition_audits.append(assert_free_conditions(sample['atom_array']))
        batch=collate_batch([sample],schema='rfproteina.datapipes.schema.proteina.ProteinaDataSample')
        batch=model.preprocess_batch_for_generation(batch)
        n=batch['padding_mask'].shape[1]
        batch['x_t']={'bb_ca':torch.zeros((1,n,3)), 'local_latents':torch.zeros((1,n,model.latent_dim))}
        batch['t']={'bb_ca':torch.full((1,),.5),'local_latents':torch.full((1,),.5)}
        batch['recycle_remaining']=None
        batches.append(batch)
    encoders={'conditioning':model.nn.cond_factory,'sequence_representation':model.nn.init_repr_factory,'pair_representation':model.nn.pair_repr_builder}
    receipt={}
    with torch.no_grad():
        for name,encoder in encoders.items():
            first=encoder(batches[0]);second=encoder(batches[1])
            if first.shape!=second.shape or not torch.isfinite(first).all() or not torch.isfinite(second).all():
                raise ValueError(f'Invalid encoded condition output: {name}')
            error=float((first-second).abs().max())
            if error!=0.:
                raise ValueError(f'Placeholder identity/geometry leaks into {name}: max difference {error}')
            receipt[name]={'shape':list(first.shape),'max_absolute_difference':error,'exactly_equal':True}
    return {'native_posttransform_condition_audits':condition_audits,'encoder_invariance':receipt,
            'scope':'CPU native feature-encoder audit at identical noisy state; no diffusion trajectory or test evaluation'}
