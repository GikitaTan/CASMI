"""Run small local CASMI comparisons without using test labels or changing a submission."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import pandas as pd

from class123_selection import DEFAULT_INPUT, PROJECT, SEED
from parallel_recall import file_hash, read_json
from strict_parallel_experiment import write_json, write_table


NATIVE = Path.home() / "casmi-parallel-lb-gap-20261210"
RESULT = PROJECT / "experiments/2026-12-10-parallel-lb-gap"
ORIGINAL = PROJECT / "casmi-e159-0524-strat-keep1-6p-as355.ipynb"
COMPETITION = "enveda-casmi26-molecule-id-mass-spectra"
EARLIER = PROJECT / "experiments/masked-parallel-multispec"
RELEASE = EARLIER / "kaggle-parallel"
MODELS = ("LTR", "V3", "V4")


def official_files(inputs):
    tests = [p for p in inputs.rglob("test.parquet") if p.parent.name.lower() == COMPETITION]
    if len(tests) != 1:
        raise ValueError("Expected exactly one local competition test file")
    return tests[0].parent


def select_test(native, inputs, count):
    comp = official_files(inputs)
    observed = pd.read_parquet(comp / "test.parquet")
    if any(c in observed for c in ("normalized_smiles", "inchikey14", "ground_truth_key", "label")):
        raise ValueError("Expected the public, label-free spectrum file")
    if not observed.spectrum_id.is_unique:
        raise ValueError("Duplicate test spectrum IDs")
    group = observed.groupby("molecule_id")
    n = group.size()
    mode = group.ionization_mode.agg(lambda x: "+".join(sorted(set(x.astype(str)))))
    spectrum_bin = pd.cut(n, bins=[0, 1, 3, float("inf")], labels=["1", "2-3", "4+"])
    meta = pd.DataFrame({"spectra": n, "mode": mode, "spectra_bin": spectrum_bin})
    if count > len(meta):
        raise ValueError("Requested more Queries than the test file contains")
    drawn = set()
    buckets = list(meta.groupby(["mode", "spectra_bin"], observed=True, sort=True))
    for i, (_, part) in enumerate(buckets):
        take = min(2, len(part), count - len(drawn))
        drawn.update(part.sample(take, random_state=SEED + i).index)
    drawn.update(meta.loc[~meta.index.isin(drawn)].sample(count - len(drawn), random_state=SEED).index)
    query = observed.loc[observed.molecule_id.isin(drawn)].copy()
    folder = native / "selection"
    folder.mkdir(parents=True, exist_ok=True)
    write_table(folder / "test_queries.parquet", query)
    write_json(folder / "selection.json", {"test_sha256": file_hash(comp / "test.parquet"), "molecules": len(drawn),
                                           "spectra": len(query), "spectrum_id_selection": "all rows per seeded test Query",
                                           "query_sha256": file_hash(folder / "test_queries.parquet")})
    return query


def test_panel(native, inputs, count):
    folder = native / "selection"
    if not (folder / "selection.json").is_file():
        return select_test(native, inputs, count)
    receipt = read_json(folder / "selection.json")
    path = folder / "test_queries.parquet"
    if (receipt["molecules"] != count or receipt["query_sha256"] != file_hash(path)
            or receipt["test_sha256"] != file_hash(official_files(inputs) / "test.parquet")):
        raise ValueError("The frozen label-free test panel changed")
    return pd.read_parquet(path)


def release_source(native):
    import hashlib

    archive = RELEASE / "runtime/casmi_parallel_runtime.zip"
    expected = read_json(RELEASE / "release.json")["runtime"]["sha256"][archive.name]
    if file_hash(archive) != expected:
        raise ValueError("The runtime archive differs from the release receipt")
    dest = native / "released_source"
    if not dest.is_dir():
        pending = dest.with_name(".released_source")
        with ZipFile(archive) as zipped:
            zipped.extractall(pending)
        pending.rename(dest)
    with ZipFile(archive) as zipped:
        for name in zipped.namelist():
            if file_hash(dest / name) != hashlib.sha256(zipped.read(name)).hexdigest():
                raise ValueError(f"Extracted runtime file differs from the official release local archive: {name}")
    # The utility modules may have been imported before the isolated source directory was staged.
    for name in ("parallel_recall", "parallel_router", "ltr_classaware_model"):
        if name in sys.modules and file_hash(Path(sys.modules[name].__file__)) != file_hash(dest / f"{name}.py"):
            raise ValueError(f"A different implementation of {name} is already imported")
    sys.path.insert(0, str(dest))
    return dest, expected


def run_parallel(native, result, inputs, count):
    query = test_panel(native, inputs, count)
    source, signature = release_source(native)
    from ltr_run import inference_features, run_feature_extraction
    from parallel_inference import check_models, last_resort, score_union
    from parallel_recall import FEATURES
    from parallel_router import query_features
    from ltr_classaware_model import router_probabilities
    import lightgbm as lgb

    work = native / "test-parallel"
    product = native / "test-parallel-features.parquet"
    active = work
    if product.is_file():
        rows = pd.read_parquet(product)
    else:
        if work.exists():
            reference = work / "guarded_reference"
            if not (reference / "audit.json").is_file():
                raise ValueError(f"Inspect unfinished reference before retrying: {work}")
            active = Path(tempfile.mkdtemp(prefix="test-parallel-retry-", dir=native))
            print(f"Reusing exact guarded reference, keeping the previous failure logs: {active}", flush=True)
            rows, reports = run_feature_extraction(query, reference, active, source, mode="inference", batch_size=100, input_root=inputs)
        else:
            rows, reports = inference_features(query, official_files(inputs) / "train.parquet", work, source,
                                                batch_size=100, input_root=inputs)
        if sum(r["query_count"] for r in reports) != query.molecule_id.nunique():
            raise ValueError("Parallel runtime did not process each selected Query")
        write_table(product, rows)
    refs = work / "guarded_reference/reference_spectra.parquet"
    model_root = source / "models"
    for variant in MODELS:
        check_models(model_root, variant)
        candidates = score_union(rows, query, model_root, variant)
        holes = set(query.molecule_id) - candidates.keys()
        if holes:
            candidates.update(last_resort(refs, query.loc[query.molecule_id.isin(holes)]))
        if len(candidates) != count:
            raise ValueError("Prediction list count differs from the fixed unlabeled sample")
        pd.Series(candidates, name="smiles").rename_axis("molecule_id").to_csv(result / f"test_parallel_{variant}.csv")
    spec = query_features(rows, query)
    router = lgb.Booster(model_file=str(model_root / "class_router.txt"))
    spec[["prob_class1", "prob_class2", "prob_class3"]] = router_probabilities(router, spec, [1, 2, 3])
    write_table(result / "test_router_features.parquet", spec.reset_index())
    write_json(result / "test_parallel_report.json", {"runtime_bundle_sha256": signature, "queries": count,
                                                       "spectra": len(query), "candidate_rows": len(rows),
                                                       "no_candidates_before_fallback": count - rows.molecule_id.nunique(),
                                                       "feature_missing": {c: float(rows[c].isna().mean()) for c in FEATURES},
                                                       "reference_sha256": file_hash(refs), "candidate_work": str(active)})
    print(f"Released parallel runtime scored {count} test Queries with {len(rows)} candidates", flush=True)


ORIGINAL_ENTRY = '''import hashlib, json, pathlib, shutil
notebook = pathlib.Path('/kaggle/working/original.ipynb')
stages = pathlib.Path('/kaggle/working/probe_stages')
stages.mkdir()
target = pathlib.Path('/kaggle/working/submission.csv')
scope = {'__name__': '__main__'}
for i, cell in enumerate(json.loads(notebook.read_bytes())['cells']):
    if cell['cell_type'] != 'code':
        continue
    print(f'ORIGINAL NOTEBOOK CELL {i} START', flush=True)
    exec(compile(''.join(cell['source']), f'original_cell_{i}', 'exec'), scope)
    if target.is_file() and i in (9, 10, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 32, 33, 34, 36, 38):
        shutil.copyfile(target, stages / f'cell_{i:02d}.csv')
    print(f'ORIGINAL NOTEBOOK CELL {i} DONE', flush=True)
if not scope['IS_RERUN'] or not target.is_file():
    raise RuntimeError('The original notebook did not run the full scoring branch')
pathlib.Path('/kaggle/working/run_receipt.json').write_text(json.dumps({
    'mode': 'full_rerun_on_local_sample',
    'original_notebook_sha256': hashlib.file_digest(notebook.open('rb'), 'sha256').hexdigest(),
    'submission_sha256': hashlib.file_digest(target.open('rb'), 'sha256').hexdigest(),
    'molecules': len(scope['SAMPLE_IDS']),
}, indent=2))
'''


NAMESPACE = '''set -eu
root=$1
inputs=$2
fixture=$3
working=$4
competition=$5
python=$6
assets=$7
plot_deps=$8
mkdir -p "$root/usr" "$root/dev" "$root/sys" "$root/etc" "$root/home" "$root/proc" "$root/tmp" "$root/kaggle/input" "$root/kaggle/working"
mkdir -p "$root$assets"
mount --rbind /usr "$root/usr"
mount --rbind /dev "$root/dev"
mount --rbind /sys "$root/sys"
mount --bind /etc "$root/etc"
mount --bind /home "$root/home"
mount --bind /proc "$root/proc"
mount --rbind "$assets" "$root$assets"
mount -o remount,bind,ro "$root$assets"
ln -s usr/bin "$root/bin"
ln -s usr/lib "$root/lib"
ln -s usr/lib64 "$root/lib64"
for folder in "$inputs"/*; do
    [ -d "$folder" ] || continue
    name=${folder##*/}
    [ "$name" != "$competition" ] || continue
    mkdir -p "$root/kaggle/input/$name"
    mount --bind "$folder" "$root/kaggle/input/$name"
    mount -o remount,bind,ro "$root/kaggle/input/$name"
done
official=/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra
mkdir -p "$root$official"
mount --bind "$fixture" "$root$official"
mount -o remount,bind,ro "$root$official"
mount --bind "$working" "$root/kaggle/working"
export KAGGLE_IS_COMPETITION_RERUN=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PIP_NO_INDEX=1
export PATH="/usr/lib/wsl/lib:$PATH"
export PYTHONPATH="$plot_deps${PYTHONPATH:+:$PYTHONPATH}"
exec chroot "$root" "$python" /kaggle/working/probe_entry.py
'''


def run_original(native, result, inputs, count):
    query = test_panel(native, inputs, count)
    comp = official_files(inputs)
    base = native / "test-original"
    if (base / "run_receipt.json").is_file():
        work = base
    else:
        work = Path(tempfile.mkdtemp(prefix=".test-original-", dir=native))
        fixture = work / "competition_fixture"
        fixture.mkdir()
        (fixture / "train.parquet").symlink_to(comp / "train.parquet")
        write_table(fixture / "test.parquet", query)
        order = pd.read_csv(comp / "sample_submission.csv", dtype=str, keep_default_na=False)
        order.loc[order.molecule_id.isin(query.molecule_id)].to_csv(fixture / "sample_submission.csv", index=False)
        shutil.copyfile(ORIGINAL, work / "original.ipynb")
        (work / "probe_entry.py").write_text(ORIGINAL_ENTRY, encoding="utf-8")
        # Mount paths only inside a new user/pid/mount/network namespace. The Notebook bytes and all model paths stay original.
        view = Path(tempfile.mkdtemp(prefix=".kaggle-view-", dir=native))
        print(f"Running the original Notebook unchanged on {count} test Queries. Logs: {work}", flush=True)
        with (work / "notebook.log").open("w", encoding="utf-8") as log:
            run = subprocess.run(["unshare", "-Urmpn", "--fork", "--mount-proc", "/bin/sh", "-s", "--",
                                  str(view), str(inputs), str(fixture), str(work), comp.name, sys.executable,
                                  str(PROJECT / "inputs"), str(native / ".plot-deps")],
                                 input=NAMESPACE, text=True, stdout=log, stderr=subprocess.STDOUT)
        if run.returncode:
            print("\n".join((work / "notebook.log").read_text(errors="replace").splitlines()[-24:]), flush=True)
            raise RuntimeError(f"Original Notebook exited with {run.returncode}: {work}")
        work.rename(base)
        work = base
    receipt = read_json(work / "run_receipt.json")
    pred = pd.read_csv(work / "submission.csv", dtype=str, keep_default_na=False)
    if (receipt["original_notebook_sha256"] != file_hash(ORIGINAL) or receipt["submission_sha256"] != file_hash(work / "submission.csv")
            or not pred.molecule_id.is_unique or set(pred.molecule_id) != set(query.molecule_id) or pred.smiles.eq("").any()):
        raise ValueError("Original output does not cover the exact selected test structure list")
    shutil.copyfile(work / "submission.csv", result / "test_original.csv")
    write_json(result / "test_original_report.json", {**receipt, "spectra": len(query), "work": str(work)})
    print(f"Original full Notebook scored {count} test Queries", flush=True)


def run_thinning(native, result, inputs, count):
    from masked_parallel_experiment import NATIVE as original_native, verify_spectra
    from run_ltr_holdout import actual_queries

    source, signature = release_source(native)
    from ltr_run import run_feature_extraction
    from parallel_inference import score_union

    folder = EARLIER / "class1"
    full = pd.read_parquet(folder / "validation_queries.parquet")
    counts = full.groupby("molecule_id").size()
    chosen = counts.loc[counts.gt(3)].sample(count, random_state=SEED).index
    before = full.loc[full.molecule_id.isin(chosen)].copy()
    after = before.groupby("molecule_id", sort=True).sample(n=3, random_state=SEED).reset_index(drop=True)
    if not after.groupby("molecule_id").size().eq(3).all():
        raise ValueError("Thinning must retain three spectra per selected molecule")
    plan = original_native / "class1/plan"
    ref = plan / "guarded_reference"
    anchor = read_json(plan / "receipt.json")["reference_sha256"]
    if file_hash(ref / "reference_spectra.parquet") != anchor:
        raise ValueError("The fixed Class 1 reference has changed")
    work = native / "thinned-class1"
    table = native / "thinned-class1-features.parquet"
    if table.is_file():
        rows = pd.read_parquet(table)
    else:
        print(f"Thinning only the query side for {count} Class 1 validation molecules, using their original reference", flush=True)
        rows, reports = run_feature_extraction(after, ref, work, source, mode="train", batch_size=100, input_root=inputs)
        if len(reports) != 1:
            raise RuntimeError("Expected one thinning batch")
        batch = work / reports[0]["batch"]
        observed = actual_queries(batch, after)
        verify_spectra(batch, observed.to_dict(), after.groupby("molecule_id").spectrum_id.agg(frozenset))
        write_table(table, rows)
    label = pd.read_parquet(folder / "validation_labels.parquet")
    label = label.loc[label.molecule_id.isin(chosen)].set_index("molecule_id").ground_truth_key.to_dict()
    initial = pd.read_parquet(folder / "validation_features.parquet")
    initial = initial.loc[initial.molecule_id.isin(chosen)].drop(columns="label")
    from ltr_features import identity

    outputs = []
    for state, feat, spectra in (("full", initial, before), ("three", rows, after)):
        seen = feat.groupby("molecule_id").candidate_key.agg(set).to_dict()
        for variant in MODELS:
            lists = score_union(feat, spectra, source / "models", variant)
            for mid, target in label.items():
                keys = [identity(s) for s in lists.get(mid, "").split(";") if s]
                place = keys.index(target) + 1 if target in keys else 0
                outputs.append({"molecule_id": mid, "query_side": state, "variant": variant,
                                "union_hit": target in seen.get(mid, set()), "rank": place, "top1": place == 1,
                                "rr": 1. / place if place else 0.})
    report = pd.DataFrame(outputs)
    report.to_csv(result / "thinning_per_query.csv", index=False)
    summary = report.groupby(["query_side", "variant"]).agg(queries=("molecule_id", "size"), union_hits=("union_hit", "sum"),
                                                               top1_hits=("top1", "sum"), mrr=("rr", "mean")).reset_index()
    summary.to_csv(result / "thinning_summary.csv", index=False)
    write_json(result / "thinning_report.json", {"molecules": count, "full_spectra": len(before), "retained_spectra": len(after),
                                                 "reference_sha256": anchor, "runtime_sha256": signature,
                                                 "label_policy": "Class 1 labels read only after candidate retrieval"})
    print(summary.to_string(index=False), flush=True)


def run_matched_baseline(native, result, inputs, count):
    from classaware_audit import bootstrap
    from masked_parallel_experiment import verify_spectra
    from multispec_router_experiment import baseline_sources
    from run_ltr_holdout import actual_queries

    query = test_panel(native, inputs, count)
    reference = native / "test-parallel/guarded_reference"
    wanted = read_json(result / "test_parallel_report.json")["reference_sha256"]
    if file_hash(reference / "reference_spectra.parquet") != wanted:
        raise ValueError("The reference-controlled baseline would use a different library")
    scope = bootstrap(native / ".matched-runtime", inputs, SEED, count, transform=baseline_sources)
    work = Path(tempfile.mkdtemp(prefix="test-matched-baseline-", dir=native))
    print(f"Running full STRAT with the same guarded reference and Query rows: {work}", flush=True)
    _, reports = scope["run_feature_extraction"](query, reference, work, scope["SOURCE_ROOT"], mode="inference",
                                                 input_root=inputs, batch_size=100)
    if len(reports) != 1 or reports[0]["receipt"]["official_candidate_input"] != "submission.csv after STRAT":
        raise ValueError("Expected one full-profile STRAT output")
    batch = work / reports[0]["batch"]
    mapping = actual_queries(batch, query)
    verify_spectra(batch, mapping.to_dict(), query.groupby("molecule_id").spectrum_id.agg(frozenset))
    pred = pd.read_csv(batch / "submission.csv", dtype=str, keep_default_na=False)
    if set(pred.molecule_id) != set(mapping.index) or set(mapping.values) != set(query.molecule_id):
        raise ValueError("Reference-controlled baseline missed a selected test Query")
    pred.assign(molecule_id=pred.molecule_id.map(mapping)).to_csv(result / "test_matched_baseline.csv", index=False)
    write_json(result / "test_matched_baseline_report.json", {"work": str(work), "spectra": len(query), "queries": len(mapping),
                                                               "reference_sha256": wanted, "kind": "full STRAT under the released reference policy"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("parallel", "original", "thin", "matched"))
    parser.add_argument("--native", type=Path, default=NATIVE)
    parser.add_argument("--result", type=Path, default=RESULT)
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--count", type=int, default=18)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    native, result, inputs = args.native.resolve(), args.result.resolve(), args.inputs.resolve(strict=True)
    native.mkdir(parents=True, exist_ok=True)
    result.mkdir(parents=True, exist_ok=True)
    {"parallel": run_parallel, "original": run_original, "thin": run_thinning,
     "matched": run_matched_baseline}[args.stage](native, result, inputs, args.count)


if __name__ == "__main__":
    main()
