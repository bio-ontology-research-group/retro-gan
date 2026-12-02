#!/usr/bin/env python3
"""Reproduce retron structure/source overlap from pinned sequences and MMseqs TSVs.

Default prepares exact inputs and parses existing alignments. --run-alignments runs
only absent searches; no frozen output is overwritten. MMseqs2 v15-6f452 was used.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

FIELDS='query,target,fident,alnlen,qstart,qend,qlen,tstart,tend,tlen'
RT_POLICY='70percent_identity_80percent_bidirectional_coverage_connected_components'
COMBINED_POLICY='union RT70/80bidirectional andRNA80/80bidirectional orRNA90/90shorter60nt, plus all entities withinentry'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path):return [json.loads(x) for x in Path(path).read_text().splitlines()]


def preserve(path, text):
    if path.exists():
        if path.read_text()!=text:
            try:equal=json.loads(path.read_text())==json.loads(text)
            except json.JSONDecodeError:equal=False
            if not equal:raise ValueError('Existing artifact differs from regeneration: '+str(path))
    else:path.write_text(text)


def parse_tsv(path):
    for line in path.read_text().splitlines():
        q,t,fi,aln,qs,qe,ql,ts,te,tl=line.split('\t')
        qs,qe,ql,ts,te,tl=map(int,(qs,qe,ql,ts,te,tl))
        yield q,t,float(fi),(qs,qe,ql,ts,te,tl)


def passes(kind, identity, positions):
    qs,qe,ql,ts,te,tl=positions;qc=(abs(qe-qs)+1)/ql;tc=(abs(te-ts)+1)/tl
    main=identity>=(.7 if kind=='rt' else .8) and min(qc,tc)>=.8
    fragment=identity>=(.7 if kind=='rt' else .9) and (qc if ql<=tl else tc)>=(.8 if kind=='rt' else .9) and min(abs(qe-qs)+1,abs(te-ts)+1)>=(100 if kind=='rt' else 60)
    return main,fragment,qc,tc


class Groups:
    def __init__(self, names):self.parent={n:n for n in names}
    def find(self,x):
        while self.parent[x]!=x:x=self.parent[x]
        return x
    def union(self,a,b):self.parent[self.find(a)]=self.find(b)
    def groups(self):
        result={}
        for x in self.parent:result.setdefault(self.find(x),[]).append(x)
        return list(result.values())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('data/structure_reference'));p.add_argument('--source-pairs',type=Path,default=Path('data/benchmark/full5518_source_audit_v1/pairs_with_clusters.jsonl'));p.add_argument('--model-pairs',type=Path,default=Path('data/benchmark/full5518_model_v1/model_pairs.jsonl'));p.add_argument('--mmseqs',default='mmseqs');p.add_argument('--run-alignments',action='store_true');p.add_argument('--threads',type=int,default=4);a=p.parse_args();root=a.root;work=root/'overlap';work.mkdir(parents=True,exist_ok=True)
    entities=rows(root/'entities.jsonl');model={r['pair_id']:r for r in rows(a.model_pairs)}
    all_rows=[];seen=set()
    for row in rows(a.source_pairs)+list(model.values()):
        if row['pair_id'] in seen:continue
        seen.add(row['pair_id']);all_rows.append(row)
    for kind,field in [('rt','rt_sequence'),('rna','rna_sequence')]:
        unique={}
        for row in all_rows:unique.setdefault(row[field],[]).append({'pair_id':row['pair_id'],'benchmark_role':row.get('benchmark_role'),'split':row.get('split'),'evaluation_group':row.get('evaluation_group')})
        preserve(root/f'{kind}_target.fasta',''.join(f'>{i}\n{s.replace("U","T") if kind=="rna" else s}\n' for i,s in enumerate(unique)))
        preserve(root/f'{kind}_target_index.json',json.dumps({str(i):{'sequence':s,'records':rs} for i,(s,rs) in enumerate(unique.items())},indent=2)+'\n')
    rt=[e for e in entities if e['role']=='retron_RT_or_RT_effector_fusion'];rna=[e for e in entities if e['role']=='RNA']
    preserve(root/'rt_entities.fasta',''.join(f">{r['pdb_id']}_{r['entity_id']}\n{r['sequence']}\n" for r in rt))
    preserve(root/'rna_queries_dna_alphabet.fasta',''.join(f">{r['pdb_id']}_{r['entity_id']}\n{r['sequence'].replace('U','T')}\n" for r in rna))
    commands=[]
    for kind,query,target,filename in [('rt','rt_entities.fasta','rt_target.fasta','rt.tsv'),('rna','rna_queries_dna_alphabet.fasta','rna_target.fasta','rna_verified.tsv'),('rt','rt_entities.fasta','rt_entities.fasta','rt_structure_self.tsv'),('rna','rna_queries_dna_alphabet.fasta','rna_queries_dna_alphabet.fasta','rna_structure_self.tsv')]:
        cmd=[a.mmseqs,'easy-search',str(root/query),str(root/target),str(work/filename),str(work/(filename+'.work')),'--threads',str(a.threads),'--prefilter-mode','2','--search-type','1' if kind=='rt' else '3','--alignment-mode','3','--min-seq-id','0.7' if kind=='rt' else '0.8','-c','0','--max-seqs','10000','--max-accept','10000','--max-rejected','10000','-e','1000000','--mask','0','--comp-bias-corr','0','--format-output',FIELDS,'--remove-tmp-files','1']+(['--strand','2'] if kind=='rna' else [])
        commands.append(cmd)
        if not (work/filename).exists():
            if not a.run_alignments:raise ValueError('Missing saved alignment; use --run-alignments: '+filename)
            with (work/(filename+'.run.log')).open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    hits=[]
    for kind,filename in [('rt','rt.tsv'),('rna','rna_verified.tsv')]:
        index=json.loads((root/f'{kind}_target_index.json').read_text())
        for q,t,identity,positions in parse_tsv(work/filename):
            main,fragment,qc,tc=passes(kind,identity,positions)
            if main or fragment:
                qs,qe,ql,ts,te,tl=positions
                for row in index[t]['records']:
                    pid=row['pair_id'];hits.append({'kind':kind,'structure_entity':q,'pair_id':pid,'is_frozen_main_pair':pid in model,'split':model[pid]['split'] if pid in model else row['split'],'benchmark_role':row['benchmark_role'],'evaluation_group':row['evaluation_group'],'identity':identity,'query_coverage':qc,'target_coverage':tc,'main_bidirectional_rule':main,'source_fragment_containment_guard':fragment,'query_bounds':[qs,qe],'target_bounds':[ts,te]})
    preserve(work/'qualifying_hits.jsonl',''.join(json.dumps(h)+'\n' for h in hits))
    proteins=Groups([r['pdb_id']+'_'+r['entity_id'] for r in rt])
    for q,t,identity,positions in parse_tsv(work/'rt_structure_self.tsv'):
        if passes('rt',identity,positions)[0]:proteins.union(q,t)
    protein_groups=proteins.groups();preserve(work/'structure_rt_groups.json',json.dumps({'policy':RT_POLICY,'groups':protein_groups},indent=2)+'\n')
    combined=Groups([x.split('_')[0] for g in protein_groups for x in g])
    for group in protein_groups:
        for x in group:combined.union(group[0].split('_')[0],x.split('_')[0])
    for q,t,identity,positions in parse_tsv(work/'rna_structure_self.tsv'):
        main,fragment,_,_=passes('rna',identity,positions)
        if main or fragment:combined.union(q.split('_')[0],t.split('_')[0])
    preserve(work/'combined_structure_groups.json',json.dumps({'groups':combined.groups(),'rule':COMBINED_POLICY},indent=2)+'\n')
    executable=shutil.which(a.mmseqs)
    inputs=[a.source_pairs,a.model_pairs,root/'entities.jsonl',root/'rt_target.fasta',root/'rna_target.fasta',root/'rt_target_index.json',root/'rna_target_index.json',root/'rt_entities.fasta',root/'rna_queries_dna_alphabet.fasta']
    outputs=[work/x for x in ('rt.tsv','rna_verified.tsv','rt_structure_self.tsv','rna_structure_self.tsv','qualifying_hits.jsonl','structure_rt_groups.json','combined_structure_groups.json')]
    receipt={'status':'regenerated_and_existing_frozen_artifacts_verified','source_script_sha256':sha(__file__),'input_sha256':{str(p):sha(p) for p in inputs},'output_sha256':{str(p):sha(p) for p in outputs},'commands':commands,'mmseqs_version':subprocess.check_output([a.mmseqs,'version'],text=True).strip(),'mmseqs_executable_sha256':sha(executable) if executable else None,'alignments_rerun':a.run_alignments,'structure_combined_groups':len(combined.groups()),'main_overlap_pairs':len({h['pair_id'] for h in hits if h['is_frozen_main_pair']})}
    (work/'reproduction_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({'verified':True,'system_groups':len(combined.groups()),'qualifying_edges':len(hits)}))

if __name__=='__main__':main()
