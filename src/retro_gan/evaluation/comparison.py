"""Paired retrieval comparisons resampling frozen independent query groups."""
import numpy as np
from retro_gan.evaluation.retrieval import query_metrics


def compare_retrieval(scores, reference, positives, groups, seed=17, replicates=1000):
    scores,reference,positives=map(np.asarray,(scores,reference,positives))
    if scores.shape!=reference.shape or scores.shape!=positives.shape or len(groups)!=scores.shape[0]:
        raise ValueError('Paired scores, positives and groups must align')
    differences=[]; grouped={}
    for i,(s,r,p) in enumerate(zip(scores,reference,positives)):
        value=query_metrics(s,p)['mrr']-query_metrics(r,p)['mrr']
        differences.append(value);grouped.setdefault(str(groups[i]),[]).append(value)
    if not differences:raise ValueError('No retrieval queries')
    confidence=None
    if len(grouped)>=5:
        values=list(grouped.values());rng=np.random.default_rng(seed)
        estimates=[float(np.mean([v for i in rng.integers(len(values),size=len(values)) for v in values[i]])) for _ in range(replicates)]
        confidence=np.quantile(estimates,[.025,.975]).tolist()
    return {'delta_mrr':float(np.mean(differences)),'n_queries':len(differences),
            'n_independent_groups':len(grouped),'group_bootstrap_95pct':confidence,
            'positive_delta_favors':'trained_model','bootstrap_replicates':replicates}
