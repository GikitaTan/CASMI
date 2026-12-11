"""Measure candidate loss, ordering effects, and spectrum shift for the CASMI parallel release."""

import argparse
import ast
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from class123_evaluate import read_rankings
from class123_selection import DEFAULT_INPUT, PROJECT, SEED
from masked_parallel_experiment import NATIVE as ARCHIVED_NATIVE
from multispec_router_experiment import legacy_work
from parallel_lb_probe import EARLIER, MODELS, NATIVE, RESULT, official_files, release_source
from parallel_recall import CHANNELS, FEATURES, file_hash, read_json
from run_ltr_holdout import actual_queries
from strict_parallel_experiment import write_json


NAMES = {"LTR": "Parallel_LTR", "V3": "Parallel_V3_Router", "V4": "Parallel_V4_Experts"}


def frozen_validation(root):
    checked = []
    for c in (1, 2, 3):
        folder = root / f"class{c}"
        truth = pd.read_parquet(folder / "validation_labels.parquet")
        query = pd.read_parquet(folder / "validation_queries.parquet")
        features = pd.read_parquet(folder / "validation_features.parquet")
        if len(truth) != 50 or not truth.molecule_id.is_unique or set(query.molecule_id) != set(truth.molecule_id):
            raise ValueError(f"Validation Class {c} was not frozen")
        checked.append((truth, query, features))
    return [pd.concat(tables, ignore_index=True) for tables in zip(*checked)]


def original_validation_lists(truth, query):
    baseline = {}
    for c, cases in truth.groupby("class_label"):
        ids = set(cases.molecule_id)
        selected = query.loc[query.molecule_id.isin(ids)]
        work, observations, ref, _ = legacy_work(c, ARCHIVED_NATIVE, selected)
        for batch in work:
            receipt = read_json(batch / "ltr_batch_receipt.json")
            if receipt["official_candidate_input"] != "submission.csv after STRAT" or Path(receipt["reference_path"]).resolve() != ref.resolve():
                raise ValueError(f"Archived baseline paths disagree: {batch}")
            current = read_rankings(batch / "submission.csv")
            mapping = actual_queries(batch, observations)
            for mid, external in mapping.items():
                if external in ids:
                    if external in baseline:
                        raise ValueError("A validation Query appears in more than one baseline batch")
                    baseline[external] = current[mid]
    if set(baseline) != set(truth.molecule_id):
        raise ValueError("Baseline lists do not cover every labelled validation Query")
    return baseline


def summarize_spectra(observed, dataset, c):
    group = observed.groupby("molecule_id", sort=False)
    sizes = group.size()
    modes = observed.ionization_mode.astype(str).str.lower()
    negative = observed.assign(negative=modes.str.startswith("neg")).groupby("molecule_id").negative.any()
    mean_precursor = group.precursor_mz.median()
    instruments = observed.instrument_type.fillna("missing").astype(str).value_counts(normalize=True)
    return {"dataset": dataset, "class_label": c, "molecules": len(sizes), "spectra": len(observed),
            "spectra_per_query_mean": float(sizes.mean()), "spectra_q25": float(sizes.quantile(.25)),
            "spectra_median": float(sizes.median()), "spectra_q75": float(sizes.quantile(.75)),
            "one_spectrum_share": float(sizes.eq(1).mean()), "at_most_three_share": float(sizes.le(3).mean()),
            "has_negative_mode_share": float(negative.mean()), "median_precursor_mz": float(mean_precursor.median()),
            "precursor_mz_q25": float(mean_precursor.quantile(.25)), "precursor_mz_q75": float(mean_precursor.quantile(.75)),
            "top_instruments": ", ".join(f"{k} ({v:.1%})" for k, v in instruments.iloc[:4].items())}


def profile_spectra(inputs, result):
    tables = []
    for label, path, split in (("train_900", EARLIER, "train"),
                               ("train_1800", PROJECT / "experiments/masked-parallel-multispec-1800", "train"),
                               ("validation_150", EARLIER, "validation")):
        parts = []
        for c in (1, 2, 3):
            observations = pd.read_parquet(path / f"class{c}/{split}_queries.parquet")
            parts.append(observations)
            tables.append(summarize_spectra(observations, label, c))
        tables.append(summarize_spectra(pd.concat(parts, ignore_index=True), label, 0))
    dummy = pd.read_parquet(official_files(inputs) / "test.parquet")
    tables.append(summarize_spectra(dummy, "competition_local_dummy", 0))
    table = pd.DataFrame(tables)
    table.to_csv(result / "spectrum_distribution.csv", index=False)
    print(table[["dataset", "class_label", "molecules", "spectra_median", "at_most_three_share", "median_precursor_mz"]].to_string(index=False))


def official_keys(strings, identify):
    # An invalid or repeated original answer still occupies its original rank for scoring.
    return [identify(s) for s in strings]


def channel_comparison(left, right):
    rows = []
    for channel in CHANNELS:
        left_channel, right_channel = (table.loc[table[f"{channel}_present"].eq(1)]
                                       .set_index(["molecule_id", "candidate_key"]) for table in (left, right))
        shared = left_channel.index.intersection(right_channel.index)
        feature = f"{channel}_score"
        a, b = (source.loc[shared, feature].to_numpy() for source in (left_channel, right_channel))
        rows.append({"channel": channel, "left_rows": len(left_channel), "right_rows": len(right_channel),
                     "shared_rows": len(shared), "common_score_changes": int((~np.isclose(a, b, equal_nan=True)).sum())})
    return pd.DataFrame(rows)


def reciprocal(rank):
    return 1. / rank if 1 <= rank <= 25 else 0.


def position(keys, answer):
    return keys.index(answer) + 1 if answer in keys else 0


def candidate_lists(rows, query, models):
    from parallel_inference import check_models, score_union
    from ltr_features import identity

    orders = {}
    for variant in MODELS:
        check_models(models, variant)
        orders[variant] = {mid: official_keys(text.split(";"), identity)
                           for mid, text in score_union(rows, query, models, variant).items()}
    return orders


def paired_summary(group):
    summary = []
    for (c, variant), frame in group:
        old, new = frame.baseline_rank, frame.parallel_rank
        summary.append({"class_label": int(c), "variant": variant, "queries": len(frame),
                        "baseline_hit": int(old.gt(0).sum()), "truth_in_parallel_union": int(frame.truth_in_union.sum()),
                        "parallel_hit_at25": int(new.gt(0).sum()), "baseline_target_missing_from_union":
                        int((old.gt(0) & ~frame.truth_in_union).sum()), "parallel_only_target":
                        int((old.eq(0) & frame.truth_in_union).sum()),
                        "baseline_top1_missing_from_union": int((~frame.baseline_top1_in_union).sum()),
                        "baseline_top1_missing_from_parallel_top25": int(frame.baseline_top1_parallel_rank.eq(0).sum()),
                        "top1_changes": int(frame.top1_changed.sum()), "top1_gained": int((old.ne(1) & new.eq(1)).sum()),
                        "top1_lost": int((old.eq(1) & new.ne(1)).sum()), "median_shared_top25": float(frame.shared_top25.median()),
                        "baseline_mrr": float(frame.baseline_rr.mean()), "parallel_mrr": float(frame.parallel_rr.mean()),
                        "mrr_delta_removed_candidate": float(frame.mrr_loss_absent_from_union.mean()),
                        "mrr_delta_new_candidate": float(frame.mrr_gain_candidate_not_in_baseline.mean()),
                        "mrr_delta_both_reachable": float(frame.mrr_change_both_reachable.mean()),
                        "baseline_leader_plus_ltr_mrr": float(frame.baseline_leader_plus_ltr_rr.mean())})
    result = pd.DataFrame(summary)
    if not np.allclose(result.parallel_mrr - result.baseline_mrr,
                       result[["mrr_delta_removed_candidate", "mrr_delta_new_candidate", "mrr_delta_both_reachable"]].sum(axis=1)):
        raise ValueError("Candidate pool and ranking effects do not reconstruct the paired difference")
    return result


def validation_baseline_checkpoints(result):
    source = EARLIER / "baseline-router-comparison/legacy_module_ranking_by_class.csv"
    stages = {"frozen_Engine1_Engine2_PubChem_fusion": "frozen_fusion",
              "frozen_ICE_Glacier_mask_adjustment": "ice_glacier_adjustment",
              "outer_NPF": "before_e180x", "outer_E180X": "after_e180x",
              "outer_Virtual_Tier": "after_vt", "outer_STRAT": "final_strat"}
    metrics = ["recall_at25", "top1_accuracy", "mrr_at25"]
    archived = pd.read_csv(source).loc[lambda d: d.module.isin(stages)]
    if (len(archived) != len(stages) * 3 or archived.duplicated(["module", "class_label"]).any()
            or not archived.queries.eq(archived.queries_with_module_output).all()):
        raise ValueError("Incomplete Baseline checkpoints on the frozen validation panel")
    archived = archived.assign(checkpoint=archived.module.map(stages))[["checkpoint", "class_label", "queries", *metrics]]
    totals = []
    for name, group in archived.groupby("checkpoint", sort=False):
        averages = np.average(group[metrics], axis=0, weights=group.queries)
        totals.append(dict(checkpoint=name, class_label=0, queries=group.queries.sum(), **dict(zip(metrics, averages))))
    pd.concat([archived, pd.DataFrame(totals)], ignore_index=True).to_csv(result / "validation_baseline_checkpoints.csv", index=False)


def replay_e180x_provenance(native, inputs, result):
    source, _ = release_source(native)
    from ltr_features import identity

    tree = ast.parse((source / "outer/24.py").read_text(encoding="utf-8"))
    names = {"ex_sets", "ex_keyer", "ex_reorder"}
    helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in helpers} != names:
        raise ValueError("The original E180X helper definitions changed")
    functions = {}
    exec(compile(ast.Module(body=helpers, type_ignores=[]), "published_e180x_helpers", "exec"), functions)
    source_sets, order = functions["ex_sets"], functions["ex_reorder"]
    key = functions["ex_keyer"]()
    complete_a, complete_b, _ = source_sets(official_files(inputs) / "train.parquet", inputs)
    truth, query, _ = frozen_validation(EARLIER)
    rows = []
    for c, labels in truth.groupby("class_label"):
        targets = labels.set_index("molecule_id").ground_truth_key.to_dict()
        batches, observations, reference, _ = legacy_work(c, ARCHIVED_NATIVE, query.loc[query.molecule_id.isin(targets)])
        masked_a, masked_b, _ = source_sets(reference, inputs)
        seen = set()
        for batch in batches:
            match = actual_queries(batch, observations)
            pre = read_rankings(batch / "class123_stages/outer_NPF.csv")
            after = read_rankings(batch / "class123_stages/outer_E180X.csv")
            for internal, mid in match.items():
                if mid not in targets:
                    continue
                if mid in seen:
                    raise ValueError("Duplicate archived Query in the E180X replay")
                seen.add(mid)
                candidates = pre[internal]
                keys = [key(s) for s in candidates]
                reproduced = order(candidates, keys, masked_a, masked_b)
                if reproduced != after[internal]:
                    raise ValueError(f"E180X replay differs from archived ordering for {mid}")
                corrected = order(candidates, keys, complete_a, complete_b)
                for scenario, ranking in (("before_e180x", candidates), ("archived_masked_provenance", reproduced),
                                          ("original_provenance", corrected)):
                    place = position(official_keys(ranking, identity), targets[mid])
                    rows.append({"class_label": c, "source_policy": scenario, "molecule_id": mid,
                                 "hit_at25": 0 < place <= 25, "top1": place == 1, "rr": reciprocal(place),
                                 "changed_from_archived": ranking != reproduced})
        if seen != targets.keys():
            raise ValueError(f"Class {c} E180X replay has incomplete Query coverage")
    detail = pd.DataFrame(rows)
    summary = detail.groupby(["class_label", "source_policy"]).agg(queries=("rr", "size"), hits_at25=("hit_at25", "sum"),
                                                                      top1=("top1", "sum"), mrr=("rr", "mean"),
                                                                      changed_lists=("changed_from_archived", "sum")).reset_index()
    summary.to_csv(result / "validation_e180x_provenance.csv", index=False)
    print(summary.to_string(index=False))


def run_validation(native, result):
    source, package = release_source(native)
    from ltr_features import identity

    truth, query, feats = frozen_validation(EARLIER)
    base_lists = {mid: official_keys(s, identity) for mid, s in original_validation_lists(truth, query).items()}
    orders = candidate_lists(feats.drop(columns="label"), query, source / "models")
    union = feats.groupby("molecule_id").candidate_key.agg(set).to_dict()
    spectra = query.groupby("molecule_id").size()
    records = []
    for mid, c, target in truth[["molecule_id", "class_label", "ground_truth_key"]].itertuples(index=False, name=None):
        base = base_lists[mid]
        base_rank = position(base, target)
        base_rr = reciprocal(base_rank)
        in_union = target in union[mid]
        for variant, pred in orders.items():
            current = pred[mid]
            rank = position(current, target)
            rr = reciprocal(rank)
            keep = [base[0], *[key for key in current if key != base[0]]][:25]
            records.append({"molecule_id": mid, "class_label": c, "variant": variant, "spectra": int(spectra[mid]),
                            "truth_in_union": in_union, "baseline_rank": base_rank, "parallel_rank": rank,
                            "baseline_rr": base_rr, "parallel_rr": rr, "baseline_leader_plus_ltr_rr": reciprocal(position(keep, target)),
                            "baseline_top1_in_union": base[0] in union[mid], "baseline_top1_parallel_rank": position(current, base[0]),
                            "top1_changed": base[0] != current[0], "shared_top25": len(set(base) & set(current)),
                            "mrr_loss_absent_from_union": -base_rr if not in_union else 0.,
                            "mrr_gain_candidate_not_in_baseline": rr if not base_rank else 0.,
                            "mrr_change_both_reachable": rr - base_rr if base_rank and in_union else 0.})
    rows = pd.DataFrame(records)
    rows.to_parquet(result / "validation_per_query.parquet", index=False)
    summary = paired_summary(rows.groupby(["class_label", "variant"], sort=True))
    total_rows = rows.assign(class_label=0)
    overall = paired_summary(total_rows.groupby(["class_label", "variant"], sort=True))
    complete = pd.concat([summary, overall], ignore_index=True)
    expected = pd.read_csv(EARLIER / "baseline-router-comparison/models_by_class.csv").set_index(["class_label", "module"])
    for row in summary.itertuples(index=False):
        if (not np.isclose(row.parallel_mrr, expected.loc[(row.class_label, NAMES[row.variant]), "mrr_at25"])
                or not np.isclose(row.baseline_mrr, expected.loc[(row.class_label, "Baseline"), "mrr_at25"])):
            raise ValueError("Released scoring differs from the earlier ranked results")
    complete.to_csv(result / "validation_retrieval_vs_ranking.csv", index=False)
    validation_baseline_checkpoints(result)
    counts = []
    for (c, bucket, variant), part in rows.assign(spectra_bin=np.where(rows.spectra.le(3), "1-3", "4+")).groupby(
            ["class_label", "spectra_bin", "variant"]):
        counts.append({"class_label": c, "spectra_bin": bucket, "variant": variant, "queries": len(part),
                       "baseline_mrr": float(part.baseline_rr.mean()), "parallel_mrr": float(part.parallel_rr.mean())})
    pd.DataFrame(counts).to_csv(result / "validation_by_spectrum_count.csv", index=False)
    booster = lgb.Booster(model_file=str(source / "models/parallel_ltr.txt"))
    gain = booster.feature_importance("gain")
    pd.DataFrame({"feature": booster.feature_name(), "gain": gain, "gain_fraction": gain / gain.sum()}).sort_values(
        "gain", ascending=False).to_csv(result / "released_ltr_feature_importance.csv", index=False)
    write_json(result / "validation_replay.json", {"runtime_sha256": package, "models_match_archived_scores": True,
                                                   "labelled_queries": len(truth),
                                                   "baseline_kind": "reference-masked post-STRAT local validation, not original production libraries"})
    print(complete[["class_label", "variant", "baseline_top1_missing_from_union", "top1_lost", "top1_gained", "baseline_mrr", "parallel_mrr"]].to_string(index=False))


def test_comparison(native, result):
    release_source(native)
    from ltr_features import identity

    baseline = {mid: official_keys(s, identity) for mid, s in read_rankings(result / "test_original.csv").items()}
    baselines = {"original": baseline}
    matched, head_changes = {}, []
    matched_batch = None
    if (result / "test_matched_baseline.csv").is_file():
        report = read_json(result / "test_matched_baseline_report.json")
        if report["reference_sha256"] != read_json(result / "test_parallel_report.json")["reference_sha256"]:
            raise ValueError("The reference-controlled comparison uses another spectral library")
        matched = {mid: official_keys(s, identity) for mid, s in read_rankings(result / "test_matched_baseline.csv").items()}
        matched_batch = Path(report["work"]) / "batch_0000"
        baselines["same_reference"] = matched
        write_json(result / "test_original_vs_matched.json", {
            "queries": len(baseline), "same_top1": sum(base[0] == matched[mid][0] for mid, base in baseline.items()),
            "original_leader_in_matched_top25": sum(base[0] in matched[mid] for mid, base in baseline.items()),
            "comparison": "original public assets and references versus full STRAT under the release reference policy",
        })
    union = pd.read_parquet(native / "test-parallel-features.parquet")
    keys = union.groupby("molecule_id").candidate_key.agg(set).to_dict()
    evidence = union.set_index(["molecule_id", "candidate_key"])
    engine1 = union.loc[union.engine1_score.notna()].sort_values(["molecule_id", "engine1_score", "engine1_rank"],
                                                               ascending=[True, False, True], kind="stable")
    engine1_leader = engine1.drop_duplicates("molecule_id").set_index("molecule_id").candidate_key.to_dict()
    report = []
    for v in MODELS:
        pred = {mid: official_keys(s, identity) for mid, s in read_rankings(result / f"test_parallel_{v}.csv").items()}
        for kind, lists in baselines.items():
            if set(pred) != set(lists):
                raise ValueError("Baseline and released test diagnostics contain different Queries")
            for mid, base in lists.items():
                now = pred[mid]
                rank = position(now, base[0])
                parent, winner = (mid, base[0]), (mid, now[0])
                report.append({"molecule_id": mid, "baseline_kind": kind, "variant": v, "baseline_candidates": len(base),
                               "parallel_union_candidates": len(keys.get(mid, set())), "parallel_final_candidates": len(now),
                               "same_top1": base[0] == now[0], "baseline_top1_in_union": base[0] in keys.get(mid, set()),
                               "same_as_engine1_highest_score": now[0] == engine1_leader.get(mid),
                               "baseline_top1_rank_in_parallel": rank, "shared_top25": len(set(base) & set(now)),
                               "baseline_top1_library_evidence": evidence.loc[parent, "engine2_library_score"] if parent in evidence.index else np.nan,
                               "parallel_top1_library_evidence": evidence.loc[winner, "engine2_library_score"] if winner in evidence.index else np.nan})
        for mid, controlled in matched.items():
            original, shared_reference, parallel = baseline[mid][0], controlled[0], pred[mid][0]
            head_changes.append({"molecule_id": mid, "variant": v,
                                 "original_equals_controlled": original == shared_reference,
                                 "controlled_equals_parallel": shared_reference == parallel,
                                 "original_equals_parallel": original == parallel})
    rows = pd.DataFrame(report)
    rows.to_csv(result / "test_candidate_divergence.csv", index=False)
    stats = rows.groupby(["baseline_kind", "variant"]).agg(queries=("molecule_id", "size"), same_top1=("same_top1", "sum"),
                                       baseline_top1_in_union=("baseline_top1_in_union", "sum"),
                                       same_as_engine1_highest_score=("same_as_engine1_highest_score", "sum"),
                                       shared_top25_median=("shared_top25", "median"),
                                       baseline_top1_kept=("baseline_top1_rank_in_parallel", lambda x: int(x.gt(0).sum()))).reset_index()
    stats.to_csv(result / "test_candidate_divergence_summary.csv", index=False)
    print(stats.to_string(index=False))
    if head_changes:
        paired = pd.DataFrame(head_changes).groupby(["variant", "original_equals_controlled", "controlled_equals_parallel",
                                                     "original_equals_parallel"]).size().rename("queries").reset_index()
        paired.to_csv(result / "test_reference_and_rerank_disagreement.csv", index=False)

    if (result / "test_original_report.json").is_file():
        work = Path(read_json(result / "test_original_report.json")["work"])
        steps = {9: "Frozen fusion and neural ranking", 10: "RRF and Physical", 13: "Mass and Document Prior",
                 14: "N1C", 15: "N1C DL1", 17: "APEX External Library", 18: "P5 Tail", 19: "FR3–25",
                 20: "APRIOR", 21: "UNIQ", 22: "NPX", 23: "NPF", 24: "E180X", 32: "Analog",
                 33: "VT", 34: "VT–Analog agreement", 36: "Formula, AN2 and 6P", 38: "STRAT"}
        previous, history = {}, []
        observed = {}
        for i, caption in steps.items():
            at = read_rankings(work / f"probe_stages/cell_{i:02d}.csv")
            if not at:
                continue
            current = {mid: official_keys(s, identity) for mid, s in at.items() if mid in baseline}
            for mid, keys_here in current.items():
                for rank, k in enumerate(keys_here, 1):
                    if k == baseline[mid][0]:
                        observed.setdefault(mid, (i, caption, rank))
            shared = set(current) & set(previous)
            history.append({"cell": i, "stage": caption, "queries": len(current),
                            "changed_rank1_from_previous": sum(current[m][0] != previous[m][0] for m in shared),
                            "new_candidate_rows_from_previous": sum(len(set(current[m]) - set(previous[m])) for m in shared),
                            "covered_final_baseline_leader": sum(baseline[m][0] in current[m] for m in current)})
            previous = current
        pd.DataFrame(history).to_csv(result / "test_original_stage_changes.csv", index=False)
        absent = []
        for mid, rank in baseline.items():
            stage, caption, place = observed.get(mid, (None, None, None))
            absent.append({"molecule_id": mid, "first_baseline_leader_stage": stage, "stage_name": caption,
                           "rank_at_first_appearance": place, "in_parallel_union": rank[0] in keys.get(mid, set())})
        pd.DataFrame(absent).to_csv(result / "test_baseline_leader_source.csv", index=False)

    visible = pd.read_parquet(native / "selection/test_queries.parquet")
    if not set(visible.molecule_id) == set(baseline):
        raise ValueError("Test contrast changed the seeded sample")
    if matched_batch is not None:
        from parallel_recall import StructureCache, build_features

        mapping = actual_queries(matched_batch, visible)
        if set(mapping.values) != set(baseline):
            raise ValueError("Same-reference channel comparison has a different Query roster")
        with StructureCache(native / "diagnostic_identity.sqlite", workers=4) as cache:
            full_union = build_features(matched_batch, mapping.to_dict(), cache)
        channel_comparison(full_union, union).rename(columns={"left_rows": "full_baseline_exports",
                                                               "right_rows": "parallel_exports"}).to_csv(
            result / "test_reference_channel_parity.csv", index=False)
    library = []
    for tag, frame in [("test_18", union), ("validation_150", frozen_validation(EARLIER)[2])]:
        for feature in ("engine1_score", "engine2_library_score", "pubchem_score", "analog_score", "vt_score"):
            peak = frame.groupby("molecule_id")[feature].max()
            library.append({"dataset": tag, "feature": feature, "queries_with_score": int(peak.notna().sum()),
                            "query_max_median": float(peak.median()), "query_max_q25": float(peak.quantile(.25)),
                            "query_max_q75": float(peak.quantile(.75))})
    pd.DataFrame(library).to_csv(result / "raw_score_shift.csv", index=False)


def pretraining_overlap(native, inputs, result):
    release_source(native)
    from classaware_audit import identify_aliases
    from ltr_features import identity

    truth, query, _ = frozen_validation(EARLIER)
    raw = pd.read_parquet(official_files(inputs) / "train.parquet", columns=["normalized_smiles"])
    first = query.drop_duplicates("molecule_id").set_index("molecule_id").spectrum_id.str[4:].astype(int)
    smiles = pd.Series(raw.normalized_smiles.iloc[first.to_numpy()].to_numpy(), index=first.index)
    del raw
    truth["ground_truth_smiles"] = truth.molecule_id.map(smiles)
    if not truth.ground_truth_smiles.map(identity).eq(truth.ground_truth_key).all():
        raise ValueError("Validation source records fail the official identity join")
    fold = inputs / "casmi26-fold-safe-fpnet"
    audit = read_json(fold / "SPLIT_AUDIT.json")
    checkpoint = read_json(fold / "MODEL_INPUTS.json")
    pool_sha = next(value for key, value in audit["input_sha256"].items() if key.endswith("/train_structs.parquet"))
    split_sha = next(value for key, value in audit["input_sha256"].items() if key.endswith("/split.parquet"))
    pool_path = next(p for p in inputs.rglob("train_structs.parquet") if file_hash(p) == pool_sha)
    split_path = fold / "split.parquet"
    if file_hash(split_path) != split_sha or file_hash(fold / checkpoint["checkpoint"]) != checkpoint["checkpoint_sha256"]:
        raise ValueError("FPNet training split or model differs from the documented release")
    pool = pd.read_parquet(pool_path, columns=["sid", "smiles"])
    removed = pd.read_parquet(split_path, columns=["sid", "fold"])
    trained_ids = pool.loc[~pool.sid.isin(removed.loc[removed.fold.ne("train"), "sid"])]
    if (len(pool) != audit["training_structure_rows"] or len(removed) != audit["excluded_structure_rows"]
            or len(pool) - len(trained_ids) != len(removed)):
        raise ValueError("The published FPNet fold does not reconstruct the audit's train-side count")
    aliases = identify_aliases(trained_ids.smiles, truth, workers=4, progress=True)
    truth["in_fpnet_fold0_training_structure_table"] = truth.ground_truth_key.isin(aliases.values())
    per_class = truth.groupby("class_label").in_fpnet_fold0_training_structure_table.agg(queries="size", overlap="sum")
    per_class.to_csv(result / "pretraining_fold0_overlap.csv")
    write_json(result / "pretraining_fold0_report.json", {"train_structure_table_sha256": pool_sha,
                                                           "excluded_split_sha256": split_sha,
                                                           "checkpoint_sha256": checkpoint["checkpoint_sha256"],
                                                           "fold0_train_structure_rows": len(trained_ids),
                                                           "validation_queries": len(truth),
                                                           "same_official_identity": int(truth.in_fpnet_fold0_training_structure_table.sum()),
                                                           "scope": "published fold train-side structure membership, not individual historical spectra or batches"})
    print(per_class.to_string(), flush=True)


def archive_and_score_ablation(native, result):
    source, _ = release_source(native)
    from ltr_classaware_model import RANKER_PARAMS
    from ltr_features import identity
    from parallel_recall import StructureCache, build_features

    truth, query, frozen = frozen_validation(EARLIER)
    expected = pd.read_csv(EARLIER / "baseline-router-comparison/models_by_class.csv").set_index(["class_label", "module"])
    c1 = truth.loc[truth.class_label.eq(1)].set_index("molecule_id").ground_truth_key.to_dict()
    obs = query.loc[query.molecule_id.isin(c1)]
    work, _, _, _ = legacy_work(1, ARCHIVED_NATIVE, obs)
    if len(work) != 1:
        raise ValueError("The matched Class 1 baseline should contain one full batch")
    mapping = actual_queries(work[0], obs)
    if set(mapping.values) != set(c1):
        raise ValueError("Full and truncated executions use different Class 1 Queries")
    with StructureCache(native / "diagnostic_identity.sqlite", workers=4) as cache:
        full = build_features(work[0], mapping.to_dict(), cache)
    light = frozen.loc[frozen.molecule_id.isin(c1)].drop(columns="label")
    channel_comparison(full, light).rename(columns={"left_rows": "archived_full_rows", "right_rows": "truncated_rows"}).to_csv(
        result / "class1_archive_parity.csv", index=False)
    from parallel_inference import score_union
    archived = score_union(full, obs, source / "models", "LTR")
    old_rr = float(np.mean([reciprocal(position(official_keys(archived.get(mid, "").split(";"), identity), target))
                            for mid, target in c1.items()]))

    train = pd.concat([pd.read_parquet(EARLIER / f"class{c}/train_features.parquet") for c in (1, 2, 3)], ignore_index=True)
    groups = train.groupby("molecule_id").label.agg(["min", "max"])
    usable = groups.index[groups['min'].eq(0) & groups['max'].eq(1)]
    fit = train.loc[train.molecule_id.isin(usable)].sort_values(["molecule_id", "candidate_key"], kind="stable")
    chosen = [name for name in FEATURES if name != "engine1_score"]
    learner = lgb.LGBMRanker(**RANKER_PARAMS)
    learner.fit(fit[chosen], fit.label, group=fit.groupby("molecule_id", sort=False).size().tolist())
    scores = learner.predict(frozen[chosen])
    targets = truth.set_index("molecule_id").ground_truth_key.to_dict()
    results = []
    for tag, table in (("drop_engine1_score_and_refit", frozen.assign(score=scores)),
                       ("raw_engine1_score", frozen.assign(score=frozen.engine1_score))):
        ordered = table.sort_values(["molecule_id", "score", "reciprocal_rank_sum", "candidate_key"],
                                    ascending=[True, False, False, True], kind="stable")
        rank = ordered.groupby("molecule_id").candidate_key.agg(list).to_dict()
        for c, group in truth.groupby("class_label"):
            places = [position(rank[mid], targets[mid]) for mid in group.molecule_id]
            results.append({"variant": tag, "class_label": c, "mrr": float(np.mean([reciprocal(p) for p in places])),
                            "top1": float(np.mean([p == 1 for p in places])),
                            "reference_mrr": float(expected.loc[(c, "Parallel_LTR"), "mrr_at25"])})
    pd.DataFrame(results).to_csv(result / "engine1_score_ablation.csv", index=False)
    write_json(result / "archive_parity_report.json", {"labelled_queries": len(c1),
                                                        "rerank_full_archive_union_mrr": old_rr,
                                                        "rerank_truncated_union_mrr": float(expected.loc[(1, "Parallel_LTR"), "mrr_at25"])})
    print(pd.DataFrame(results).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("profile", "validation", "test", "pretraining", "ablation", "e180x"))
    parser.add_argument("--native", type=Path, default=NATIVE)
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--result", type=Path, default=RESULT)
    args = parser.parse_args()
    native, inputs, result = args.native.resolve(), args.inputs.resolve(strict=True), args.result.resolve()
    result.mkdir(parents=True, exist_ok=True)
    if args.stage == "profile":
        profile_spectra(inputs, result)
    elif args.stage == "validation":
        run_validation(native, result)
    elif args.stage == "test":
        test_comparison(native, result)
    elif args.stage == "pretraining":
        pretraining_overlap(native, inputs, result)
    elif args.stage == "e180x":
        replay_e180x_provenance(native, inputs, result)
    else:
        archive_and_score_ablation(native, result)


if __name__ == "__main__":
    main()
