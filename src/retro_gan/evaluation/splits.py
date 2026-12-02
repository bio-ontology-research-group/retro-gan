"""Split connected components of partner identities and optional homology clusters.

Without supplied homology clusters this blocks exact sequence reuse only. It does
not establish generalization across close homologs. No labels or scores are used.
"""
from collections import defaultdict
import hashlib
import random


class SplitError(ValueError):
    pass


def digest(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def partner_keys(record):
    keys = [("rt_exact", digest(record["rt_sequence"])),
            ("rna_exact", digest(record["rna_sequence"]))]
    for field in ("rt_cluster", "rna_cluster", "locus_cluster"):
        if record.get(field) not in (None, ""):
            keys.append((field, str(record[field])))
    return keys


def components(records):
    """Union transitively across either partner, including many-to-many pairs."""
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, record in enumerate(records):
        for key in partner_keys(record):
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    result = defaultdict(list)
    for i in range(len(records)):
        result[find(i)].append(i)
    return list(result.values())


def audit_split(records, assignments):
    if len(records) != len(assignments):
        raise SplitError("Assignment count differs from record count")
    seen = {}
    for r, split in zip(records, assignments):
        if split not in ("train", "validation", "test"):
            raise SplitError("Unknown split " + str(split))
        for key in partner_keys(r):
            if key in seen and seen[key] != split:
                raise SplitError(f"Partner/cluster leakage: {key[0]} crosses {seen[key]} and {split}")
            seen[key] = split
    return True


def clustered_split(records, seed=17, fractions=(.7, .15, .15), min_train=8,
                    min_eval=3, holdout_source=None, require_homology=False):
    if len(fractions) != 3 or any(x <= 0 for x in fractions) or abs(sum(fractions)-1) > 1e-8:
        raise SplitError("Three positive fractions summing to one are required")
    if require_homology and any(not r.get("rt_cluster") or not r.get("rna_cluster") for r in records):
        raise SplitError("Both RT and RNA homology clusters must be provided for every pair")
    groups = components(records)
    if len(groups) < 3:
        raise SplitError(f"Only {len(groups)} independent partner components; cannot make three splits")
    rng = random.Random(seed)
    rng.shuffle(groups)
    # Stable random order breaks same-size ties; largest first reduces imbalance.
    groups.sort(key=len, reverse=True)
    labels = ("train", "validation", "test")
    targets = [len(records)*f for f in fractions]
    sizes = [0, 0, 0]
    assignments = [None] * len(records)
    held = []
    if holdout_source:
        held = [g for g in groups if any(records[i].get("source_release") == holdout_source for i in g)]
        if not held:
            raise SplitError("Requested held-out source is absent")
        for group in held:
            for i in group:
                assignments[i] = "test"
            sizes[2] += len(group)
        groups = [g for g in groups if g not in held]
    for group in groups:
        choices = range(2 if holdout_source else 3)
        # Fill smallest fraction of its target; keeps very large groups intact.
        dest = min(choices, key=lambda j: sizes[j] / targets[j])
        for i in group:
            assignments[i] = labels[dest]
        sizes[dest] += len(group)
    audit_split(records, assignments)
    for label, minimum in (("train", min_train), ("validation", min_eval), ("test", min_eval)):
        rows = [r for r, s in zip(records, assignments) if s == label]
        nrt = len({r["rt_sequence"] for r in rows})
        nrna = len({r["rna_sequence"] for r in rows})
        if min(nrt, nrna) < minimum:
            raise SplitError(f"{label} has {nrt} RTs and {nrna} RNAs; requires at least {minimum} of each")
    return assignments, {
        "method": "connected_partner_components",
        "protection": "provided_homology_clusters_and_exact_sequences" if all(
            r.get("rt_cluster") and r.get("rna_cluster") for r in records) else "exact_sequences_and_any_available_clusters_only",
        "n_components": len(components(records)),
        "largest_component_pairs": max(map(len, components(records))),
        "seed": seed,
        "pair_counts": dict(zip(labels, sizes)),
        "holdout_source": holdout_source,
        "homology_generalization_claim_allowed": bool(require_homology),
    }
