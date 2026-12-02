"""Opt-in, inference-only empty-mask shortcut; never changes upstream source or weights.

Only exactly-zero coordinates and an all-false boolean pair mask qualify. This
is the observed unconditional motif case, not a general distance approximation.
The surrounding dense initializer, including process_pll/pooling/project_pll,
is untouched. Production runners do not import or enable this module.
"""
from contextlib import contextmanager
import inspect
from pathlib import Path
from types import MethodType

from .joint_diffusion import file_sha, verify_source

BLOCKS_SHA256='0d46006a53adf7b5e6d01fca4b704365f0448dcd092ab095a9ebf9aeee3b7244'
ENCODERS_SHA256='32b33529a7391d2831f08d645d858f952ab6f82c7e52b23f7a407ae8ddb50469'


def _eligibility(module,pos,mask):
    import torch
    if module.training or torch.is_grad_enabled():return 'training_or_grad_enabled'
    if not isinstance(pos,torch.Tensor) or not isinstance(mask,torch.Tensor):return 'non_tensor'
    if pos.requires_grad or mask.requires_grad:return 'input_requires_grad'
    if pos.device.type not in {'cpu','cuda'} or pos.device!=mask.device:return 'unsupported_device'
    if pos.dtype not in {torch.float32,torch.bfloat16} or mask.dtype!=torch.bool:return 'unsupported_input_dtype'
    if pos.ndim not in {2,3} or pos.shape[-1]!=3 or pos.shape[-2]<1:return 'unsupported_position_shape'
    expected=tuple(pos.shape[:-2])+(pos.shape[-2],pos.shape[-2],1)
    if tuple(mask.shape)!=expected:return 'unsupported_mask_shape'
    if torch.is_autocast_enabled(pos.device.type) and torch.get_autocast_dtype(pos.device.type)!=torch.bfloat16:
        return 'unsupported_autocast_dtype'
    if module.n_freqs!=32 or not isinstance(module.c_atompair,int) or module.c_atompair<1:
        return 'unsupported_embedding_dimensions'
    for name,in_features in [('output_proj',64),('process_valid_mask',1)]:
        layer=getattr(module,name,None)
        if (type(layer) is not torch.nn.Linear or layer.bias is not None or layer.training
                or layer.in_features!=in_features or layer.out_features!=module.c_atompair
                or layer.weight.device!=pos.device or layer.weight.dtype!=torch.float32
                or layer._forward_hooks or layer._forward_pre_hooks):
            return 'unsupported_projection'
        # Each sinusoidal component is bounded by1. This conservative row-L1
        # limit is vastly below FP32/BF16 overflow, including the BF16 cast.
        weights=layer.weight.detach()
        if not bool(torch.isfinite(weights).all()) or not bool((weights.abs().sum(-1)<=1_000_000).all()):
            return 'nonfinite_or_unbounded_projection'
    if bool(mask.any()):return 'nonzero_pair_mask'
    if not bool(torch.isfinite(pos).all()) or bool((pos!=0).any()):return 'nonzero_or_nonfinite_positions'
    return None


def _forward(module,original,pos,valid_mask,stats):
    import torch
    reason=_eligibility(module,pos,valid_mask)
    if reason is None:
        # Run the exact original single-point expression under current autocast.
        # In particular its linear→boolean multiply→linear/add promotion chooses
        # the dtype, rather than assuming that the coordinate dtype is returned.
        probe=original(pos.new_zeros((1,3)),torch.zeros((1,1,1),dtype=torch.bool,device=pos.device))
        if probe.dtype not in {torch.float32,torch.bfloat16} or not bool(torch.isfinite(probe).all()) or bool((probe!=0).any()):
            reason='native_probe_not_finite_zero'
        else:
            shape=tuple(valid_mask.shape[:-1])+(module.c_atompair,)
            result=torch.zeros(shape,dtype=probe.dtype,device=pos.device)
            stats['fast_calls']+=1
            stats['output_dtypes'].append(str(result.dtype))
            stats['output_shapes'].append(list(result.shape))
            return result
    stats['fallback_calls']+=1
    stats['fallback_reasons'][reason]=stats['fallback_reasons'].get(reason,0)+1
    return original(pos,valid_mask)


@contextmanager
def zero_mask_sinusoidal(module,source):
    """Temporarily replace one verified native instance; restore it on every exit."""
    import rfd3na.model.layers.blocks as blocks
    source=Path(source).resolve();identity=verify_source(source)
    files=source/'models/rfd3na/src/rfd3na/model/layers'
    if file_sha(files/'blocks.py')!=BLOCKS_SHA256 or file_sha(files/'encoders.py')!=ENCODERS_SHA256:
        raise ValueError('Native embedding/initializer implementation differs from reviewed source')
    if (type(module) is not blocks.SinusoidalDistEmbed
            or Path(inspect.getsourcefile(type(module).forward)).resolve()!=files/'blocks.py'
            or 'forward' in module.__dict__):
        raise ValueError('Only the untouched pinned native SinusoidalDistEmbed instance is supported')
    original=module.forward
    stats={'optimization':'exact_zero_coordinate_all_false_boolean_mask','source':identity,
           'blocks_sha256':BLOCKS_SHA256,'encoders_sha256':ENCODERS_SHA256,
           'fast_calls':0,'fallback_calls':0,'fallback_reasons':{},'output_dtypes':[],'output_shapes':[],
           'dense_downstream_operations_changed':False,'low_memory_mode_enabled':False}
    def wrapped(self,pos,valid_mask):return _forward(self,original,pos,valid_mask,stats)
    module.forward=MethodType(wrapped,module)
    try:yield stats
    finally:del module.forward
