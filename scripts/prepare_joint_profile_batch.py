#!/usr/bin/env python3
"""Prepare one immutable interim profile batch; never launch searches or training."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from prepare_joint_rf3_panel import portable_record,ref,sha
from retro_gan.models import joint_benchmark
from retro_gan.evaluation import joint_sequences


def prepare(config,output):
    spec=json.loads(config.read_text())
    if spec['scope']!='interim_profiles_only_no_training_novelty':raise ValueError('Wrong diagnostic scope')
    refs=spec['refs']
    for entry in list(refs.values())+spec['records']:
        if sha(entry['path'])!=entry['sha256']:raise ValueError('Batch source changed: '+entry['path'])
    if output.exists():raise ValueError('Output must be new')
    output.mkdir(parents=True);(output/'records').mkdir()
    derived=[];relocations=[]
    for i,entry in enumerate(spec['records']):
        source=Path(entry['path']);converted=[];changes=[]
        for row in map(json.loads,source.read_text().splitlines()):
            new,changed=portable_record(row);converted.append(new)
            changes.append({'design_id':row['design_id'],'changed_paths':changed})
        target=output/'records'/f'{i:03d}.jsonl'
        target.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in converted))
        derived.append(target);relocations.append({'original':entry,'derived':ref(target),'changes':changes})
    joint_benchmark.index(SimpleNamespace(planned=Path(refs['planned']['path']),pairs=Path(refs['pairs']['path']),records=derived,output=output/'index'))
    query_ids=spec['query_design_ids']
    (output/'query_design_ids.json').write_text(json.dumps(query_ids,indent=2)+'\n')
    result=joint_sequences.prepare(output/'index/design_index.jsonl',output/'index/design_index_manifest.json',
        Path(refs['planned']['path']),Path(refs['pairs']['path']),None,Path(refs['panel']['path']),
        Path(spec['models']),Path(refs['hmm']['path']),output/'assessment',Path(refs['split']['path']),
        Path(refs['policy']['path']),profiles_only=True,query_design_ids=query_ids)
    (output/'batch_provenance.json').write_text(json.dumps({'config':ref(config),'source':ref(Path(__file__)),
        'index_implementation':ref(Path(joint_benchmark.__file__)),'diagnostic_implementation':ref(Path(joint_sequences.__file__)),
        'relocations':relocations,'planned_attempts':result['n_all_planned_attempts'],
        'requested_attempts':result['profile_requested_attempts'],'search_executed':False,
        'training_novelty':'unavailable; no actual qualified adaptation-training reference supplied'},indent=2)+'\n')
    print(json.dumps({'output':str(output),'planned_attempts':result['n_all_planned_attempts'],'requested_attempts':result['profile_requested_attempts'],'RT_pooled_Z':result['RT_HMM_Z']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();prepare(a.config,a.output)
