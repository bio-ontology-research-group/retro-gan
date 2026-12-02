"""Run a small, reproducible native-pair association benchmark."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import platform
import sys
import numpy as np
from retro_gan.evaluation.splits import clustered_split, digest, SplitError
from retro_gan.evaluation.retrieval import evaluate_retrieval
from retro_gan.models.features import sequence_features, RidgePairScorer, neighbor_scores, unit_rows


def load_pairs(path, allowed_evidence=("genomic_association",), allow_partial=False):
    rows, counts, ids = [], Counter(), set()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        counts["input_records"] += 1
        if r.get("evidence_type") not in allowed_evidence:
            counts["excluded_evidence"] += 1
            continue
        if not r.get("rt_sequence") or not r.get("rna_sequence"):
            counts["excluded_missing_partner"] += 1
            continue
        if not allow_partial and r.get("full_length_known") is not True:
            counts["excluded_unverified_full_length"] += 1
            continue
        if not r.get("pair_id") or r["pair_id"] in ids:
            raise ValueError("pair_id must be present and unique")
        ids.add(r["pair_id"])
        if r["rt_sequence"] != r["rt_sequence"].upper() or set(r["rt_sequence"])-set("ACDEFGHIKLMNPQRSTVWYBXZJUO*"):
            raise ValueError("Invalid normalized RT sequence")
        if r["rna_sequence"] != r["rna_sequence"].upper() or set(r["rna_sequence"])-set("ACGUNRYSWKMBDHV"):
            raise ValueError("Invalid normalized RNA sequence")
        for field, sequence in (("rt_sha256", r["rt_sequence"]), ("rna_sha256", r["rna_sequence"])):
            if r.get(field) and r[field] != digest(sequence):
                raise ValueError("Sequence checksum mismatch: " + field)
        rows.append(r)
    counts["eligible_records"] = len(rows)
    return rows, dict(counts)


def table(rows):
    rts = sorted({r["rt_sequence"] for r in rows})
    rnas = sorted({r["rna_sequence"] for r in rows})
    ri, ni = {s: i for i, s in enumerate(rts)}, {s: i for i, s in enumerate(rnas)}
    observed = np.zeros((len(rts), len(rnas)), dtype=bool)
    rtgroups, rnagroups = defaultdict(set), defaultdict(set)
    for r in rows:
        observed[ri[r["rt_sequence"]], ni[r["rna_sequence"]]] = True
        if r.get("rt_family_id"):
            rtgroups[r["rt_sequence"]].add("catalog_family:" + str(r["rt_family_id"]))
        elif r.get("rt_clade"):
            rtgroups[r["rt_sequence"]].add("mestre_clade:" + str(r["rt_clade"]))
        if r.get("rna_family"):
            rnagroups[r["rna_sequence"]].add(str(r["rna_family"]))
    # Conflicting annotations are unknown, never arbitrarily selected.
    def one(groups, s):
        values = groups[s]
        return next(iter(values)) if len(values) == 1 else None
    return rts, rnas, observed, [one(rtgroups, s) for s in rts], [one(rnagroups, s) for s in rnas]


def load_embedding_features(path, sequences, kind):
    with np.load(path, allow_pickle=False) as d:
        keys = list(d[kind + "_sha256"].astype(str))
        vectors = d[kind + "_embeddings"]
        if len(keys) != len(vectors) or len(keys) != len(set(keys)):
            raise ValueError("Malformed embedding keys")
        lookup = dict(zip(keys, vectors))
        missing = [digest(s) for s in sequences if digest(s) not in lookup]
        if missing:
            raise ValueError(f"{len(missing)} {kind} sequences lack frozen embeddings")
        matrix = np.asarray([lookup[digest(s)] for s in sequences], dtype=float)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Invalid embedding matrix")
    return matrix


def family_scores(train, query):
    _, _, mask, rtgroups, rnagroups = train
    counts = Counter()
    for i, j in zip(*np.where(mask)):
        if rtgroups[i] is not None and rnagroups[j] is not None:
            counts[rtgroups[i], rnagroups[j]] += 1
    return np.asarray([[counts.get((a, b), 0) if a and b else 0
                        for b in query[4]] for a in query[3]], dtype=float)


def run(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output directory is nonempty; use a new run name to preserve provenance")
    rows, eligibility = load_pairs(args.pairs, tuple(args.evidence), args.allow_partial_proteins)
    if args.cluster_map:
        import csv
        mapping = {}
        with open(args.cluster_map, newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if row["pair_id"] in mapping:
                    raise ValueError("Duplicate cluster-map pair_id")
                mapping[row["pair_id"]] = row
        for row in rows:
            if row["pair_id"] in mapping:
                row.update({k: mapping[row["pair_id"]].get(k) for k in ("rt_cluster", "rna_cluster", "locus_cluster")})
    split, split_info = clustered_split(rows, seed=args.seed, min_train=args.min_train,
                                       min_eval=args.min_eval, holdout_source=args.holdout_source,
                                       require_homology=args.require_homology_clusters)
    bysplit = {s: [r for r, a in zip(rows, split) if a == s] for s in ("train", "validation", "test")}
    tables = {s: table(rr) for s, rr in bysplit.items()}
    features = {}
    for label, tab in tables.items():
        features[label] = tuple(load_embedding_features(args.embeddings, tab[i], kind) if args.embeddings
                                else sequence_features(tab[i], kind) for i, kind in enumerate(("rt", "rna")))
    x, y = features["train"]
    # Alpha selected by validation association MRR; test scores are computed only after choice.
    trials = []
    for alpha in args.alphas:
        model = RidgePairScorer(alpha).fit(x, y, tables["train"][2])
        scores = model.predict(*features["validation"])
        metrics = evaluate_retrieval(scores, tables["validation"][2])
        trials.append((metrics["mrr"], alpha, model, metrics))
    best = max(trials, key=lambda t: (t[0], -t[1]))
    scores = best[2].predict(*features["test"])
    query = tables["test"]
    nx, ny = features["test"]
    controls = {
        "ridge_pair": scores,
        "nearest_training_rt_transfer": neighbor_scores(x, y, tables["train"][2], nx, ny),
        "protein_only_tied": np.zeros_like(scores),
        "rna_only_training_mean": np.broadcast_to(unit_rows(y.mean(axis=0, keepdims=True)) @ unit_rows(ny).T, scores.shape),
        "training_family_lookup": family_scores(tables["train"], query),
    }
    test_metrics = {name: evaluate_retrieval(sc, query[2], query[3]) for name, sc in controls.items()}
    # Diagnostic native-family restriction: only report queries with >=2 candidates.
    # Family labels come from annotation and never establish biochemical compatibility.
    family_diagnostic = {}
    for name, sc in controls.items():
        values, candidate_counts = [], []
        from retro_gan.evaluation.retrieval import query_metrics
        for i, positives in enumerate(query[2]):
            families = {query[4][j] for j in np.where(positives)[0] if query[4][j] is not None}
            if len(families) != 1:
                continue
            family = next(iter(families))
            mask = np.asarray([f == family for f in query[4]])
            if mask.sum() >= 2 and positives[mask].any():
                values.append(query_metrics(sc[i, mask], positives[mask]))
                candidate_counts.append(int(mask.sum()))
        if values:
            family_diagnostic[name] = {k: float(np.mean([v[k] for v in values])) for k in values[0]}
            family_diagnostic[name]["n_queries"] = len(values)
            family_diagnostic[name]["candidate_count_distribution"] = dict(Counter(candidate_counts))
            family_diagnostic[name]["candidate_count_min"] = min(candidate_counts)
            family_diagnostic[name]["candidate_count_max"] = max(candidate_counts)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "split_assignments.jsonl").open("w") as handle:
        for row, assignment in zip(rows, split):
            handle.write(json.dumps({"pair_id": row["pair_id"], "split": assignment,
                                     "rt_sha256": digest(row["rt_sequence"]), "rna_sha256": digest(row["rna_sequence"])})+"\n")
    np.savez_compressed(out / "ridge_model.npz", weights=best[2].weights, xmean=best[2].xmean,
                        xscale=best[2].xscale, ymean=best[2].ymean)
    report = {
        "task": "native_association_retrieval",
        "not_claimed": ["binding_affinity", "biochemical_specificity", "validated_generation"],
        "input_sha256": hashlib.sha256(Path(args.pairs).read_bytes()).hexdigest(),
        "embedding_file_sha256": hashlib.sha256(Path(args.embeddings).read_bytes()).hexdigest() if args.embeddings else None,
        "features": "frozen_pretrained_embeddings" if args.embeddings else "kmer_length_composition",
        "protein_scope_counts": dict(Counter(r.get("protein_scope", "unspecified") for r in rows)),
        "unverified_full_length_allowed": args.allow_partial_proteins,
        "eligibility": eligibility, "split": split_info,
        "counts": {s: {"records": len(bysplit[s]), "unique_rts": len(t[0]), "unique_rnas": len(t[1]),
                       "unique_observed_pairs": int(t[2].sum())} for s, t in tables.items()},
        "selected_ridge_alpha": best[1],
        "validation_trials": [{"alpha": a, "metrics": m} for _, a, _, m in trials],
        "test": test_metrics, "within_annotated_rna_family_diagnostic": family_diagnostic,
        "family_control_annotation": {
            "rt_catalog_family_rows": sum(bool(r.get("rt_family_id")) for r in rows),
            "rt_mestre_clade_fallback_rows": sum(not r.get("rt_family_id") and bool(r.get("rt_clade")) for r in rows),
            "test_rt_annotation_coverage": sum(g is not None for g in query[3]),
            "test_rna_annotation_coverage": sum(g is not None for g in query[4]),
            "unknown_or_unseen_lookup_behavior": "zero_score_ties",
            "catalog_family_is_not_mestre_clade": True,
        },
        "limitations": ["Unobserved combinations are unmeasured, not confirmed nonbinders.",
                        "Retrieval is among held-out split RNAs; candidate count is reported.",
                        "Frozen-model pretraining overlap with test sequences is not audited.",
                        "Exact-only splits do not exclude close homology unless cluster IDs are supplied."],
        "software": {"python": platform.python_version(), "numpy": np.__version__},
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({"output": str(out), "counts": report["counts"], "test": test_metrics}, indent=2))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--embeddings", type=Path)
    p.add_argument("--cluster-map", type=Path, help="TSV: pair_id, rt_cluster, rna_cluster, optional locus_cluster")
    p.add_argument("--require-homology-clusters", action="store_true")
    p.add_argument("--holdout-source")
    p.add_argument("--evidence", nargs="+", default=["genomic_association"])
    p.add_argument("--allow-partial-proteins", action="store_true", help="Explicit domain/partial-protein pilot; does not imply full RT context")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--min-train", type=int, default=8)
    p.add_argument("--min-eval", type=int, default=3)
    p.add_argument("--alphas", type=float, nargs="+", default=[.1, 1., 10., 100.])
    args = p.parse_args(argv)
    try:
        run(args)
    except (ValueError, SplitError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
