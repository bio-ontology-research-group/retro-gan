"""CPU trainable frozen-encoder association head with unmeasured alternatives."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import platform
import numpy as np
from retro_gan.models.baseline import table, family_scores, load_embedding_features
from retro_gan.models.features import RidgePairScorer, neighbor_scores, unit_rows, sequence_features
from retro_gan.models.generator_data import read_assigned_pairs, file_sha, fresh_directory, write_json
from retro_gan.evaluation.retrieval import evaluate_retrieval, query_metrics
from retro_gan.evaluation.comparison import compare_retrieval
from retro_gan.evaluation.splits import digest


def make_head(protein_dim, rna_dim):
    import torch
    from torch import nn
    class PairHead(nn.Module):
        def __init__(self):
            super().__init__()
            def projection(n):
                return nn.Sequential(nn.Linear(n, 256), nn.GELU(), nn.Dropout(.1), nn.Linear(256, 128))
            self.protein = projection(protein_dim)
            self.rna = projection(rna_dim)
        def forward(self, protein, rna):
            p = torch.nn.functional.normalize(self.protein(protein), dim=-1)
            r = torch.nn.functional.normalize(self.rna(rna), dim=-1)
            return p @ r.T / .1
    return PairHead()


def multi_positive_loss(scores, positives):
    import torch
    if not positives.any(1).all() or not positives.any(0).all():
        raise ValueError('Every training partner must have an observed association')
    if positives.all():
        raise ValueError('No unobserved candidate alternatives')
    known = scores.masked_fill(~positives, -torch.inf)
    return .5 * ((torch.logsumexp(scores, 1) - torch.logsumexp(known, 1)).mean()
                 + (torch.logsumexp(scores, 0) - torch.logsumexp(known, 0)).mean())


def metrics(scores, tab):
    native_rna_families = []
    for positives in tab[2]:
        known = {tab[4][j] for j in np.where(positives)[0] if tab[4][j] is not None}
        native_rna_families.append(next(iter(known)) if len(known) == 1 else None)
    result = {'rt_to_rna': evaluate_retrieval(scores, tab[2], tab[3]),
              'rt_to_rna_macro_by_native_rna_family': evaluate_retrieval(scores, tab[2], native_rna_families),
              'rna_to_rt': evaluate_retrieval(scores.T, tab[2].T, tab[4])}
    values, counts = [], []
    for i, positives in enumerate(tab[2]):
        families = {tab[4][j] for j in np.where(positives)[0] if tab[4][j] is not None}
        if len(families) != 1:
            continue
        candidate = np.asarray([x == next(iter(families)) for x in tab[4]])
        if candidate.sum() >= 2:
            values.append(query_metrics(scores[i, candidate], positives[candidate]))
            counts.append(int(candidate.sum()))
    result['within_family'] = {'n_queries': len(values), 'candidate_count_distribution': dict(Counter(counts))}
    if values:
        result['within_family'].update({k: float(np.mean([v[k] for v in values])) for k in values[0]})
    return result


def run(args):
    import torch
    torch.set_num_threads(args.threads)
    rows = read_assigned_pairs(args.pairs, args.splits, args.allow_inferred_regions, args.allow_exact_only_development)
    out = fresh_directory(args.output)
    tables = {s: table([r for r in rows if r['split'] == s]) for s in ('train', 'validation', 'test')}
    features = {s: tuple(load_embedding_features(args.embeddings, t[i], kind).astype(np.float32)
                for i, kind in enumerate(('rt', 'rna'))) for s, t in tables.items()}
    if max(features['train'][0].shape[0], features['train'][1].shape[0]) > 5000:
        raise ValueError('Full-batch head is capped at 5000 partners; implement reviewed minibatching for larger data')
    centers = [f.mean(0) for f in features['train']]
    scales = [np.maximum(f.std(0), 1e-5) for f in features['train']]
    tensors = {s: [torch.from_numpy((f-c)/v) for f,c,v in zip(ff,centers,scales)] for s,ff in features.items()}
    positives = torch.from_numpy(tables['train'][2])
    trials = []
    for lr in args.learning_rates:
        torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
        model = make_head(*[f.shape[1] for f in features['train']])
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
        best, stale, history, best_state = -1, 0, [], None
        for epoch in range(args.epochs):
            model.train(); optimizer.zero_grad(set_to_none=True)
            loss = multi_positive_loss(model(*tensors['train']), positives)
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step(); model.eval()
            with torch.inference_mode():
                score = model(*tensors['validation']).numpy()
            value = evaluate_retrieval(score, tables['validation'][2])['mrr']
            history.append({'epoch':epoch+1, 'loss':float(loss.detach()), 'validation_mrr':value})
            if value > best:
                best, stale = value, 0
                best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
            else: stale += 1
            if stale >= args.patience: break
        trials.append((best, lr, best_state, history))
    best, lr, state, history = max(trials, key=lambda x:(x[0],-x[1]))
    model.load_state_dict(state); model.eval()
    with torch.inference_mode(): pair_scores = model(*tensors['test']).numpy()
    x,y = features['train']; tx,ty = features['test']
    # Ridge selection is validation-only, sharing exactly the same frozen split.
    ridge_trials=[]
    for alpha in (.1,1.,10.,100.):
        ridge = RidgePairScorer(alpha).fit(x,y,tables['train'][2])
        value = evaluate_retrieval(ridge.predict(*features['validation']),tables['validation'][2])['mrr']
        ridge_trials.append((value,alpha,ridge))
    _,alpha,ridge=max(ridge_trials,key=lambda x:(x[0],-x[1]))
    composition={s:tuple(sequence_features(t[i],kind) for i,kind in enumerate(('rt','rna'))) for s,t in tables.items()}
    composition_trials=[]
    for ca in (.1,1.,10.,100.):
        candidate=RidgePairScorer(ca).fit(*composition['train'],tables['train'][2])
        value=evaluate_retrieval(candidate.predict(*composition['validation']),tables['validation'][2])['mrr']
        composition_trials.append((value,ca,candidate))
    _,composition_alpha,composition_ridge=max(composition_trials,key=lambda x:(x[0],-x[1]))
    controls = {'trained_projection_head':pair_scores, 'frozen_ridge':ridge.predict(tx,ty),
        'composition_ridge':composition_ridge.predict(*composition['test']),
        'nearest_training_rt':neighbor_scores(x,y,tables['train'][2],tx,ty),
        'family_lookup':family_scores(tables['train'],tables['test']),
        'protein_only_tied':np.zeros_like(pair_scores),
        'rna_only_training_mean':np.broadcast_to(unit_rows(y.mean(0,keepdims=True)) @ unit_rows(ty).T,pair_scores.shape)}
    group_map={r['rt_sequence']:r['evaluation_group'] for r in rows if r['split']=='test'}
    query_groups=[group_map[s] for s in tables['test'][0]]
    np.savez_compressed(out/'test_scores.npz',**controls,observed=tables['test'][2],
        rt_sha256=np.array([digest(s) for s in tables['test'][0]]),
        rna_sha256=np.array([digest(s) for s in tables['test'][1]]),evaluation_group=np.array(query_groups))
    with (out/'test_queries.jsonl').open('w') as handle:
        for name,scores in controls.items():
            for i,(score,positive) in enumerate(zip(scores,tables['test'][2])):
                handle.write(json.dumps({'model':name,'rt_sha256':digest(tables['test'][0][i]),
                    'evaluation_group':query_groups[i], 'candidate_count':len(tables['test'][1]),
                    'metrics':query_metrics(score,positive)})+'\n')
    torch.save(state,out/'head.pt')
    np.savez_compressed(out/'normalization.npz',protein_center=centers[0],rna_center=centers[1],
                        protein_scale=scales[0],rna_scale=scales[1])
    report={'task':'native_association_retrieval_not_affinity', 'seed':args.seed,
        'selected_learning_rate':lr,'selected_ridge_alpha':alpha,
        'selected_composition_ridge_alpha':composition_alpha,
        'ridge_validation_trials':[{'alpha':a,'mrr':m} for m,a,_ in ridge_trials],
        'composition_validation_trials':[{'alpha':a,'mrr':m} for m,a,_ in composition_trials],
        'trials':[{'learning_rate':t[1],'validation_mrr':t[0],'history':t[3]} for t in trials],
        'test':{name:metrics(score,tables['test']) for name,score in controls.items()},
        'paired_comparisons':{name:compare_retrieval(pair_scores,score,tables['test'][2],query_groups,args.seed)
                              for name,score in controls.items() if name!='trained_projection_head'},
        'pair_sha256':file_sha(args.pairs),'split_sha256':file_sha(args.splits),'embedding_sha256':file_sha(args.embeddings),
        'weights_sha256':file_sha(out/'head.pt'),'normalization_sha256':file_sha(out/'normalization.npz'),
        'protein_dim':x.shape[1],'rna_dim':y.shape[1],
        'trainable_parameters':sum(p.numel() for p in model.parameters()),
        'software':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__},
        'source_sha256':file_sha(__file__),
        'family_annotation_coverage':{'rt':sum(v is not None for v in tables['test'][3]),
                                     'rna':sum(v is not None for v in tables['test'][4])},
        'counts':{s:{'rt':len(t[0]),'rna':len(t[1]),'positive_pairs':int(t[2].sum())} for s,t in tables.items()},
        'limitations':['Unobserved contrasts are not confirmed nonbinders.',
                       'Catalog RT family labels are kept distinct from Mestre clades.',
                       'External foundation pretraining overlap is not audited.']}
    write_json(out/'metrics.json',report)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('pairs','splits','embeddings','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--allow-inferred-regions',action='store_true')
    p.add_argument('--allow-exact-only-development',action='store_true')
    p.add_argument('--learning-rates',type=float,nargs='+',default=[3e-4,1e-3])
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--threads',type=int,default=4)
    args=p.parse_args(argv)
    if min(args.epochs,args.patience,args.threads)<1 or any(lr<=0 for lr in args.learning_rates):
        p.error('Positive epochs, patience, threads and learning rates required')
    print(json.dumps(run(args),indent=2))


if __name__=='__main__':main()
