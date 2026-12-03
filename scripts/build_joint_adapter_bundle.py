#!/usr/bin/env python3
"""Package and verify the selected supplementary adapter for interim delivery."""
import argparse
import json
from pathlib import Path
import shutil

from build_study_bundle import inventory, safe_file, sha, write_json

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = "outputs/joint-adapter-delivery-v1"
FINAL = "outputs/experimental-rfd4-fragments-v1-finalized-v4"
SOURCE_SNAPSHOT = "outputs/source-audit/experimental-generation-rfd4-packed-v2"
SNAPSHOT_SHA = "223215951687dced68b351cccb7565bb7a81b432aaabd588ea096331ae2fc7ac"
FILES = {
    "adapter/adapter_model.safetensors": (f"{FINAL}/train/selected_adapter/adapter_model.safetensors", "17730ea0bbcf4c0a65143090585b85b69f95bbff1564b0131a71992d9ccfb0ed"),
    "adapter/adapter_config.json": (f"{FINAL}/train/selected_adapter/adapter_config.json", "d844243861bb78b4bf7bbcbd4323ca52c96987d13ed4f3ad35780ec182f9d07e"),
    "provenance/selection.json": (f"{FINAL}/selection.json", "b7066871d2902f33e686f8cca2487092314df1a5d6334636dc87e11ca49086a8"),
    "provenance/training.json": (f"{FINAL}/train/training.json", "0c53d08b45d973ee741dbd12d7e3daedb647ad749e7c3ba3ef42d9adcc0c1d07"),
    "provenance/experimental_training.json": (f"{FINAL}/train/experimental_training.json", "af19936f16656e66e8c9ad940dff2935ef3b02786154937c671c1a9976a26064"),
    "provenance/validation_history.json": (f"{FINAL}/train/validation_history.json", "52d7bd62e84c51bbeda83afb82fdf15b8c51af6c4934790e0bc62c0f53fa99c9"),
    "provenance/finalization.json": (f"{FINAL}/train/finalization.json", "7f42a3dcc82c40381d2203337f144b1ccd3f2c77b9b8a493d13644f57afdb43e"),
    "provenance/reload_validation.json": (f"{FINAL}/train/reload_validation.json", "523c02d5aa7c68254b1a25026589ac2d2d192c3673db96222b240925a2bcbb37"),
    "provenance/native_loss_summary.json": ("reports/joint-codesign/experimental-native-loss-result-436333.json", "9d88071e66329867985f2fabb2773ab145dd060b140bd3c1721043d00feab682"),
    "provenance/protocol.json": ("configs/joint_codesign/experimental_fragments_v1.json", "83ffd284541e4ae462e0cdeb3da661c597d400f91bfb1f3aff8413a8c81a5304"),
    "licenses/repository.txt": ("LICENSE", "165d686425fb86d82e6eb4243d7092163cbb55ee6ac63f19c855720086ac4999"),
    "licenses/RFD4-Proteina.txt": ("outputs/tools/rfd4-db115afc/LICENSE", "0927a01536709c20efa64834482fd4d50c9bb954353dbcf35c95a98675545470"),
    "README.md": ("docs/joint-adapter-model-card.md", None),
}


def verify(bundle, manifest_sha):
    bundle = bundle.absolute()
    if any(path.is_symlink() for path in (bundle, *bundle.parents)):
        raise ValueError("Bundle directory must not use symlinks")
    manifest_path = safe_file(bundle, "MANIFEST.json")
    if sha(manifest_path) != manifest_sha:
        raise ValueError("Manifest checksum mismatch")
    manifest = json.loads(manifest_path.read_text())
    tree = list(bundle.rglob("*"))
    paths = {str(path.relative_to(bundle)) for path in tree if path.is_file()}
    if any(path.is_symlink() for path in tree) or paths != set(FILES) | {"MANIFEST.json"}:
        raise ValueError("Bundle contains missing or unexpected files")
    entries, missing = inventory(bundle, FILES)
    if (missing or entries != manifest["files"] or sum(row["bytes"] for row in entries) != manifest["total_bytes"]
            or any(FILES[row["path"]][1] not in (None, row["sha256"]) for row in entries)):
        raise ValueError("Bundle contents differ from the manifest or exact selected artifacts")
    return manifest


def build(output):
    output = Path(output)
    if output.parts[:1] != ("outputs",):
        raise ValueError("Place the bundle under outputs/")
    bundle = safe_file(ROOT, str(output))
    staging = safe_file(ROOT, str(output.with_name(output.name + ".incomplete")))
    if bundle.exists() or staging.exists():
        raise FileExistsError("Bundle or staging directory already exists")
    sources = {}
    for target, (relative, expected) in FILES.items():
        path = safe_file(ROOT, relative)
        digest = sha(path)
        if expected is not None and digest != expected:
            raise ValueError("Pinned bundle source changed: " + relative)
        sources[target] = path, digest
    snapshot = safe_file(ROOT, SOURCE_SNAPSHOT + "/SHA256SUMS")
    if sha(snapshot) != SNAPSHOT_SHA:
        raise ValueError("Frozen runtime snapshot identity changed")
    selection = json.loads(sources["provenance/selection.json"][0].read_text())
    release = selection["release"]
    staging.mkdir(parents=True)
    for target, (source, digest) in sources.items():
        destination = safe_file(staging, target)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if sha(destination) != digest:
            raise ValueError("Source changed while copying: " + target)
    entries, missing = inventory(staging, FILES)
    if missing:
        raise ValueError("Bundle copy incomplete")
    manifest = {
        "format_version": 1,
        "status": "interim_supplementary_adapter",
        "benchmark_complete": False,
        "selected_update": selection["selected_update"],
        "adapter_state_sha256": selection["selected_adapter_state_sha256"],
        "upstream_release": release,
        "benchmark_replay_prerequisites": {
            "runtime_snapshot": SOURCE_SNAPSHOT,
            "runtime_manifest_sha256": SNAPSHOT_SHA,
            "prepared_manifest_sha256": selection["prepared_manifest_sha256"],
            "selection_input_policy": "Original benchmark preparation and reviewed activation are external to this bundle",
        },
        "files": entries,
        "total_bytes": sum(row["bytes"] for row in entries),
    }
    manifest_path = staging / "MANIFEST.json"
    write_json(manifest_path, manifest)
    digest = sha(manifest_path)
    verify(staging, digest)
    staging.rename(bundle)
    return digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    command = cli.add_subparsers(dest="action", required=True)
    builder = command.add_parser("build")
    builder.add_argument("--output", default=DEFAULT_OUTPUT)
    verifier = command.add_parser("verify")
    verifier.add_argument("path", type=Path)
    verifier.add_argument("--manifest-sha256", required=True)
    args = cli.parse_args()
    if args.action == "build":
        print(build(args.output))
    else:
        manifest = verify(args.path, args.manifest_sha256)
        print(f"Verified {len(manifest['files'])} files ({manifest['total_bytes']} bytes)")


if __name__ == "__main__":
    main()
