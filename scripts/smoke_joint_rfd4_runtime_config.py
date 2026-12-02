#!/usr/bin/env python
"""CPU-only reproduction and correction of native HF inference diagnostic resolution."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path

from retro_gan.models.joint_diffusion import fresh,write_json,file_sha
from retro_gan.models.joint_rfd4 import verify_release
from retro_gan.models.joint_rfd4_run import diagnostic_configs,consume_loaded_model_overrides
from retro_gan.models import joint_rfd4_run as runner


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['source','bundle','overrides','output']:p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ.pop('DATA_PATH',None)
    import torch
    import rfproteina
    from rfproteina.proteina import Proteina
    from hydra import compose,initialize_config_dir
    from omegaconf import OmegaConf
    from omegaconf.errors import InterpolationResolutionError
    release=verify_release(args.source,args.bundle)
    if not Path(rfproteina.__file__).resolve().is_relative_to(args.source.resolve()):raise ValueError('Imported source mismatch')
    overrides=json.loads(args.overrides.read_text())
    with initialize_config_dir(config_dir=str(args.source.resolve()/'configs'),version_base='1.3'):
        cfg=compose(config_name='inference',overrides=overrides)
    if Path(cfg.hf_ckpt_path).resolve()!=args.bundle.resolve():raise ValueError('Overrides select another checkpoint')
    try:OmegaConf.to_container(cfg,resolve=True)
    except InterpolationResolutionError as error:
        if 'DATA_PATH' not in str(error) or error.full_key!='ckpt_path':raise
        reproduced={'type':type(error).__name__,'full_key':error.full_key,'message':str(error)}
    else:raise ValueError('Expected original failure was not reproduced')
    torch.set_num_threads(2)
    model=Proteina.from_pretrained(args.bundle,local_files_only=True,device='cpu',nn_overrides={'attention_type':'torch'})
    consumed=consume_loaded_model_overrides(cfg)
    resolved=diagnostic_configs(cfg,model.cfg_exp)
    if 'DATA_PATH' in os.environ:raise ValueError('Audit must not fabricate the legacy data root')
    out=fresh(args.output)
    write_json(out/'receipt.json',{'status':'passed','cpu_only':True,'sampling_performed':False,
        'release':release,'original_failure_reproduced':reproduced,'load_time_nn_overrides':consumed,
        **resolved,'overrides_sha256':file_sha(args.overrides),
        'runner_sha256':file_sha(Path(runner.__file__)),
        'software':{name:importlib.metadata.version(name) for name in ['torch','hydra-core','omegaconf']},
        'implementation_sha256':file_sha(Path(__file__))})
    print(json.dumps({'status':'passed','cpu_only':True,'output':str(out)}),flush=True)

if __name__=='__main__':main()
