"""CLI entry point for reproducible 11A and 11B obesity classification audit runs."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import xgboost

from .baselines import (
    build_logistic_pipeline,
    build_majority_pipeline,
    evaluate_cv_baseline,
)
from .challenger import (
    DEFAULT_XGB_TUNING_GRID,
    CandidateScore,
    SealedHoldoutEvaluator,
    build_spec_logistic_pipeline,
    build_spec_majority_pipeline,
    build_spec_xgb_pipeline,
    evaluate_nested_tuned_xgb_cv,
    evaluate_repeated_grouped_cv,
    evaluate_source_shift_and_proximity,
    evaluate_spec_cv,
    select_model_by_one_se_rule,
    tune_xgb_within_training_fold,
)
from .features import FEATURE_SPECS
from .model_card import render_model_card
from .provenance import audit_provenance, quarantine_conflicting_groups
from .schema import (
    FEATURE_COLS,
    LABEL_ORDER,
    TARGET_COL,
    load_labeled_sources,
    load_unlabeled_test,
    sha256_file,
)
from .splitting import (
    assert_fold_local_preprocessing_invariance,
    create_locked_group_split,
)
from .synthetic import make_synthetic_sources_with_edge_cases


def _git_head_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


def run_11a_pipeline(
    *,
    competition_train_path: Path,
    original_path: Path,
    unlabeled_test_path: Path | None,
    output_dir: Path,
    random_state: int = 42,
    n_test_splits: int = 5,
    n_cv_splits: int = 10,
) -> dict[str, Any]:
    """Execute the complete 11A pipeline and emit sanitized JSON artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    df_comp, df_orig, _ = load_labeled_sources(competition_train_path, original_path)
    df_test = load_unlabeled_test(unlabeled_test_path) if unlabeled_test_path else None

    df_grouped, provenance_report = audit_provenance(df_comp, df_orig, df_test)
    provenance_report["input_checksums_sha256"] = {
        "train.csv": sha256_file(competition_train_path),
        "obesity.csv": sha256_file(original_path),
        **(
            {"test.csv": sha256_file(unlabeled_test_path)}
            if unlabeled_test_path is not None
            else {}
        ),
    }

    df_clean, _df_quarantined = quarantine_conflicting_groups(df_grouped)

    split_plan = create_locked_group_split(
        df_clean,
        n_test_splits=n_test_splits,
        test_fold_index=0,
        n_cv_splits=n_cv_splits,
        random_state=random_state,
        label_order=LABEL_ORDER,
    )
    split_manifest = split_plan.to_manifest(df_clean)

    df_dev = df_clean.iloc[split_plan.dev_indices].reset_index(drop=True)

    # Verify T2 fold-local preprocessing invariance on fold 0 of dev (never touches locked test).
    tr0, va0 = split_plan.cv_splits[0]
    invariance_check = assert_fold_local_preprocessing_invariance(
        lambda: build_logistic_pipeline(random_state=random_state),
        df_dev.iloc[tr0][list(FEATURE_COLS)],
        df_dev.iloc[tr0][TARGET_COL],
        df_dev.iloc[va0][list(FEATURE_COLS)],
    )

    majority_res = evaluate_cv_baseline(
        "majority_most_frequent",
        build_majority_pipeline,
        df_dev,
        split_plan.cv_splits,
        label_order=LABEL_ORDER,
    )
    logistic_res = evaluate_cv_baseline(
        "multinomial_logistic_regression",
        lambda: build_logistic_pipeline(random_state=random_state),
        df_dev,
        split_plan.cv_splits,
        label_order=LABEL_ORDER,
    )

    baseline_report: dict[str, Any] = {
        "protocol_status": "reproduced_11a_dev_cv_only_locked_test_sealed",
        "historical_reference_note": (
            "Historical PyCaret 10-fold CV (65570391): Dummy acc 0.1911 / F1 0.0613; "
            "Logistic Regression acc 0.8689 / F1 0.8678; Tuned XGBoost acc 0.9136 / F1 0.9134 "
            "(un-grouped random StratifiedKFold on 70% of 22,869 rows without conflict quarantine)."
        ),
        "preprocessing_invariance_check": invariance_check,
        "baselines": {
            "majority": majority_res,
            "logistic_regression": logistic_res,
        },
    }

    (output_dir / "provenance_report.json").write_text(
        json.dumps(provenance_report, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "baseline_cv_results.json").write_text(
        json.dumps(baseline_report, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "provenance_report": provenance_report,
        "split_manifest": split_manifest,
        "baseline_report": baseline_report,
    }


def run_11b_pipeline(
    *,
    competition_train_path: Path | None,
    original_path: Path | None,
    unlabeled_test_path: Path | None,
    output_dir: Path,
    manifest_11a_path: Path | None = None,
    synthetic_demo: bool = False,
    random_state: int = 42,
    n_test_splits: int = 5,
    n_cv_splits: int = 10,
    inner_splits: int = 3,
    tuning_grid: tuple[dict[str, Any], ...] = DEFAULT_XGB_TUNING_GRID,
    repeated_seeds: tuple[int, ...] = (42, 142, 242),
    repeated_n_splits: int = 5,
) -> dict[str, Any]:
    """Execute 11B: fold-local tree tuning, ablations, 1-SE selection, single locked-test eval."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if synthetic_demo:
        df_comp, df_orig = make_synthetic_sources_with_edge_cases()
        df_test = None
        source_mode = "synthetic_offline_fixture"
    else:
        assert competition_train_path is not None and original_path is not None
        df_comp, df_orig, _ = load_labeled_sources(competition_train_path, original_path)
        df_test = load_unlabeled_test(unlabeled_test_path) if unlabeled_test_path else None
        source_mode = "real_repository_csvs"

    df_grouped, provenance_report = audit_provenance(
        df_comp, df_orig, df_test, include_near_match_audit=False
    )
    df_clean, _ = quarantine_conflicting_groups(df_grouped)

    split_plan = create_locked_group_split(
        df_clean,
        n_test_splits=n_test_splits,
        test_fold_index=0,
        n_cv_splits=n_cv_splits,
        random_state=random_state,
        label_order=LABEL_ORDER,
    )
    split_manifest = split_plan.to_manifest(df_clean)

    # Verify locked_test SHA-256 matches 11A manifest if present and not in synthetic mode.
    expected_test_sha: str | None = None
    if not synthetic_demo and manifest_11a_path is not None and manifest_11a_path.exists():
        m11a = json.loads(manifest_11a_path.read_text(encoding="utf-8"))
        expected_test_sha = m11a["partition_summary"]["locked_test_row_ids_sha256"]

    df_dev = df_clean.iloc[split_plan.dev_indices].reset_index(drop=True)
    df_locked_test = df_clean.iloc[split_plan.test_indices].reset_index(drop=True)

    # Create the single-use holdout evaluator BEFORE any dev modeling so integrity is locked in.
    holdout_guard = SealedHoldoutEvaluator(
        df_dev,
        df_locked_test,
        expected_test_sha256=expected_test_sha,
        label_order=LABEL_ORDER,
    )

    # 1. Majority baseline on dev CV
    spec_raw = FEATURE_SPECS["full_raw"]
    maj_report, _ = evaluate_spec_cv(
        "majority_most_frequent",
        spec_raw,
        lambda: build_spec_majority_pipeline(spec_raw),
        df_dev,
        split_plan.cv_splits,
        label_order=LABEL_ORDER,
    )

    # 2. Logistic Regression & Nested-Tuned XGBoost across all 4 R4 feature sets on dev CV
    ablation_reports: list[dict[str, Any]] = []
    dev_reports_by_key: dict[str, dict[str, Any]] = {"majority": maj_report}
    oof_preds_by_key: dict[str, np.ndarray] = {}

    for spec_name in ("full_raw", "full_plus_bmi", "without_weight_height", "measurements_only"):
        spec = FEATURE_SPECS[spec_name]
        log_key = f"logistic_{spec_name}"
        log_rep, log_oof = evaluate_spec_cv(
            "multinomial_logistic_regression",
            spec,
            lambda s=spec: build_spec_logistic_pipeline(s, random_state=random_state),
            df_dev,
            split_plan.cv_splits,
            label_order=LABEL_ORDER,
        )
        ablation_reports.append(log_rep)
        dev_reports_by_key[log_key] = log_rep
        oof_preds_by_key[log_key] = log_oof

        xgb_key = f"tuned_xgb_{spec_name}"
        xgb_rep, xgb_oof = evaluate_nested_tuned_xgb_cv(
            "tuned_xgboost",
            spec,
            df_dev,
            split_plan.cv_splits,
            tuning_grid=tuning_grid,
            inner_splits=inner_splits,
            random_state=random_state,
            label_order=LABEL_ORDER,
        )
        ablation_reports.append(xgb_rep)
        dev_reports_by_key[xgb_key] = xgb_rep
        oof_preds_by_key[xgb_key] = xgb_oof

    # 3. Model selection on dev CV via 1-SE rule (comparing full feature candidates + majority)
    selection_candidates = [
        CandidateScore(
            name="majority",
            model_family="majority",
            feature_set="full_raw",
            complexity_rank=1,
            macro_f1_mean=maj_report["cv_fold_summary"]["macro_f1"]["mean"],
            macro_f1_se=maj_report["cv_fold_summary"]["macro_f1"]["se"],
            balanced_accuracy_mean=maj_report["cv_fold_summary"]["balanced_accuracy"]["mean"],
            accuracy_mean=maj_report["cv_fold_summary"]["accuracy"]["mean"],
        ),
        CandidateScore(
            name="logistic_full_raw",
            model_family="logistic",
            feature_set="full_raw",
            complexity_rank=2,
            macro_f1_mean=dev_reports_by_key["logistic_full_raw"]["cv_fold_summary"]["macro_f1"][
                "mean"
            ],
            macro_f1_se=dev_reports_by_key["logistic_full_raw"]["cv_fold_summary"]["macro_f1"][
                "se"
            ],
            balanced_accuracy_mean=dev_reports_by_key["logistic_full_raw"]["cv_fold_summary"][
                "balanced_accuracy"
            ]["mean"],
            accuracy_mean=dev_reports_by_key["logistic_full_raw"]["cv_fold_summary"]["accuracy"][
                "mean"
            ],
        ),
        CandidateScore(
            name="logistic_full_plus_bmi",
            model_family="logistic",
            feature_set="full_plus_bmi",
            complexity_rank=3,
            macro_f1_mean=dev_reports_by_key["logistic_full_plus_bmi"]["cv_fold_summary"][
                "macro_f1"
            ]["mean"],
            macro_f1_se=dev_reports_by_key["logistic_full_plus_bmi"]["cv_fold_summary"][
                "macro_f1"
            ]["se"],
            balanced_accuracy_mean=dev_reports_by_key["logistic_full_plus_bmi"]["cv_fold_summary"][
                "balanced_accuracy"
            ]["mean"],
            accuracy_mean=dev_reports_by_key["logistic_full_plus_bmi"]["cv_fold_summary"][
                "accuracy"
            ]["mean"],
        ),
        CandidateScore(
            name="tuned_xgb_full_raw",
            model_family="xgboost",
            feature_set="full_raw",
            complexity_rank=4,
            macro_f1_mean=dev_reports_by_key["tuned_xgb_full_raw"]["cv_fold_summary"]["macro_f1"][
                "mean"
            ],
            macro_f1_se=dev_reports_by_key["tuned_xgb_full_raw"]["cv_fold_summary"]["macro_f1"][
                "se"
            ],
            balanced_accuracy_mean=dev_reports_by_key["tuned_xgb_full_raw"]["cv_fold_summary"][
                "balanced_accuracy"
            ]["mean"],
            accuracy_mean=dev_reports_by_key["tuned_xgb_full_raw"]["cv_fold_summary"]["accuracy"][
                "mean"
            ],
        ),
        CandidateScore(
            name="tuned_xgb_full_plus_bmi",
            model_family="xgboost",
            feature_set="full_plus_bmi",
            complexity_rank=5,
            macro_f1_mean=dev_reports_by_key["tuned_xgb_full_plus_bmi"]["cv_fold_summary"][
                "macro_f1"
            ]["mean"],
            macro_f1_se=dev_reports_by_key["tuned_xgb_full_plus_bmi"]["cv_fold_summary"][
                "macro_f1"
            ]["se"],
            balanced_accuracy_mean=dev_reports_by_key["tuned_xgb_full_plus_bmi"][
                "cv_fold_summary"
            ]["balanced_accuracy"]["mean"],
            accuracy_mean=dev_reports_by_key["tuned_xgb_full_plus_bmi"]["cv_fold_summary"][
                "accuracy"
            ]["mean"],
        ),
    ]
    selection = select_model_by_one_se_rule(selection_candidates)

    # 4. Tune final XGBoost hyperparameters strictly on full dev via inner grouped CV
    selected_spec = FEATURE_SPECS[selection["selected_feature_set"]]
    dev_xgb_best_params, dev_xgb_leaderboard = tune_xgb_within_training_fold(
        df_dev,
        selected_spec,
        tuning_grid=tuning_grid,
        inner_splits=min(5, inner_splits + 2) if len(df_dev) >= 500 else inner_splits,
        random_state=random_state,
        label_order=LABEL_ORDER,
    )

    # 5. Repeated grouped validation on dev only (3x5 grouped folds)
    repeated_cv = evaluate_repeated_grouped_cv(
        df_dev,
        [
            ("majority", spec_raw, lambda: build_spec_majority_pipeline(spec_raw)),
            (
                "logistic_full_raw",
                spec_raw,
                lambda: build_spec_logistic_pipeline(spec_raw, random_state=random_state),
            ),
            (
                f"tuned_xgb_{selected_spec.name}",
                selected_spec,
                lambda: build_spec_xgb_pipeline(
                    selected_spec, params=dev_xgb_best_params, random_state=random_state
                ),
            ),
        ],
        seeds=repeated_seeds,
        n_splits=repeated_n_splits,
        label_order=LABEL_ORDER,
    )

    # 6. Source-shift and synthetic proximity sensitivity on dev only
    source_shift = evaluate_source_shift_and_proximity(
        df_dev,
        selected_spec,
        xgb_params=dev_xgb_best_params,
        oof_preds_by_model={
            "logistic": oof_preds_by_key[f"logistic_{selected_spec.name}"],
            "tuned_xgb": oof_preds_by_key[f"tuned_xgb_{selected_spec.name}"],
        },
        random_state=random_state,
        label_order=LABEL_ORDER,
    )

    # 7. Unlock and evaluate locked_test EXACTLY ONCE with the single selected model
    if selection["selected_model_family"] == "xgboost":
        final_pipeline = build_spec_xgb_pipeline(
            selected_spec, params=dev_xgb_best_params, random_state=random_state
        )
    elif selection["selected_model_family"] == "logistic":
        final_pipeline = build_spec_logistic_pipeline(selected_spec, random_state=random_state)
    else:
        final_pipeline = build_spec_majority_pipeline(selected_spec)

    locked_test_eval = holdout_guard.evaluate_once(
        selection["selected_candidate"],
        selected_spec,
        final_pipeline,
    )

    results: dict[str, Any] = {
        "metadata": {
            "run_stage": "11B",
            "source_mode": source_mode,
            "source_revision": _git_head_sha(),
            "protocol": "grouped_locked_test_nested_fold_local_tuning_1se_selection",
            "random_state": random_state,
            "label_order": list(LABEL_ORDER),
            "dev_row_ids_sha256": split_manifest["partition_summary"]["dev_row_ids_sha256"],
            "locked_test_row_ids_sha256": locked_test_eval["locked_test_row_ids_sha256"],
            "matches_11a_locked_test_manifest": bool(
                expected_test_sha is None
                or expected_test_sha == locked_test_eval["locked_test_row_ids_sha256"]
            ),
            "library_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
                "xgboost": xgboost.__version__,
            },
        },
        "provenance_summary": provenance_report["input_accounting"],
        "historical_reference": {
            "source": "obesity_risk.ipynb @ 65570391 (PyCaret un-grouped 10-fold CV on 70% split)",
            "dummy_accuracy": 0.1911,
            "logistic_accuracy": 0.8689,
            "tuned_xgboost_accuracy": 0.9136,
            "tuned_xgboost_std": 0.0094,
            "tuned_xgboost_weighted_f1": 0.9134,
        },
        "dev_cv_majority": maj_report,
        "feature_ablations": ablation_reports,
        "model_selection": selection,
        "final_dev_xgb_tuning": {
            "feature_set": selected_spec.name,
            "selected_params": dev_xgb_best_params,
            "leaderboard": dev_xgb_leaderboard,
        },
        "repeated_grouped_cv": repeated_cv,
        "source_shift_audit": source_shift,
        "locked_test_evaluation": locked_test_eval,
    }

    (output_dir / "11b_results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    model_card_md = render_model_card(results)
    (output_dir / "MODEL_CARD.md").write_text(model_card_md, encoding="utf-8")

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Obesity classification audit CLI (11A baselines and 11B challenger/holdout)."
    )
    sub = parser.add_subparsers(dest="command")

    p11a = sub.add_parser("run-11a", help="Run 11A provenance audit, locked split, and baselines.")
    p11a.add_argument("--competition-train", type=Path, default=Path("train.csv"))
    p11a.add_argument("--original-data", type=Path, default=Path("obesity.csv"))
    p11a.add_argument("--unlabeled-test", type=Path, default=Path("test.csv"))
    p11a.add_argument("--output-dir", type=Path, default=Path("outputs/11a"))
    p11a.add_argument("--random-state", type=int, default=42)
    p11a.add_argument("--n-test-splits", type=int, default=5)
    p11a.add_argument("--n-cv-splits", type=int, default=10)

    p11b = sub.add_parser(
        "run-11b",
        help="Run 11B fold-local tree tuning, ablations, 1-SE selection, holdout & model card.",
    )
    p11b.add_argument("--competition-train", type=Path, default=Path("train.csv"))
    p11b.add_argument("--original-data", type=Path, default=Path("obesity.csv"))
    p11b.add_argument("--unlabeled-test", type=Path, default=Path("test.csv"))
    p11b.add_argument("--manifest-11a", type=Path, default=Path("outputs/11a/split_manifest.json"))
    p11b.add_argument("--output-dir", type=Path, default=Path("outputs/11b"))
    p11b.add_argument("--synthetic-demo", action="store_true")
    p11b.add_argument("--random-state", type=int, default=42)
    p11b.add_argument("--n-test-splits", type=int, default=5)
    p11b.add_argument("--n-cv-splits", type=int, default=10)
    p11b.add_argument("--inner-splits", type=int, default=3)

    # Backward compatibility when invoked without subcommand (defaults to run-11a)
    if argv is None:
        import sys

        raw_args = sys.argv[1:]
    else:
        raw_args = list(argv)
    if not raw_args or raw_args[0].startswith("-"):
        raw_args = ["run-11a", *raw_args]

    args = parser.parse_args(raw_args)

    if args.command == "run-11a":
        unlabeled = args.unlabeled_test if args.unlabeled_test.exists() else None
        result = run_11a_pipeline(
            competition_train_path=args.competition_train,
            original_path=args.original_data,
            unlabeled_test_path=unlabeled,
            output_dir=args.output_dir,
            random_state=args.random_state,
            n_test_splits=args.n_test_splits,
            n_cv_splits=args.n_cv_splits,
        )
        acc = result["provenance_report"]["input_accounting"]
        maj = result["baseline_report"]["baselines"]["majority"]["cv_fold_summary"]
        log = result["baseline_report"]["baselines"]["logistic_regression"]["cv_fold_summary"]
        print(
            f"11A Input accounting: {acc['competition_s4e2_rows']} + {acc['original_uci_rows']} = "
            f"{acc['combined_labeled_rows_before_exclusions']} -> "
            f"quarantined {acc['quarantined_conflicting_label_rows']} "
            f"({acc['quarantined_conflicting_label_groups']} groups) -> "
            f"{acc['modeling_rows_after_conflict_exclusion']} modeling rows"
        )
        print(
            f"Majority 10-fold grouped CV: acc={maj['accuracy']['mean']:.4f}, "
            f"macro_f1={maj['macro_f1']['mean']:.4f} (SE={maj['macro_f1']['se']:.4f})"
        )
        print(
            f"Logistic 10-fold grouped CV: acc={log['accuracy']['mean']:.4f}, "
            f"macro_f1={log['macro_f1']['mean']:.4f} (SE={log['macro_f1']['se']:.4f})"
        )
        print(f"Artifacts saved under: {args.output_dir}")
        return 0

    # run-11b
    unlabeled = (
        args.unlabeled_test
        if (not args.synthetic_demo and args.unlabeled_test.exists())
        else None
    )
    fast_grid = (
        (
            {"max_depth": 3, "learning_rate": 0.1, "min_child_weight": 1, "n_estimators": 25},
            {"max_depth": 4, "learning_rate": 0.15, "min_child_weight": 2, "n_estimators": 25},
        )
        if args.synthetic_demo
        else DEFAULT_XGB_TUNING_GRID
    )
    res = run_11b_pipeline(
        competition_train_path=None if args.synthetic_demo else args.competition_train,
        original_path=None if args.synthetic_demo else args.original_data,
        unlabeled_test_path=unlabeled,
        output_dir=args.output_dir,
        manifest_11a_path=args.manifest_11a,
        synthetic_demo=args.synthetic_demo,
        random_state=args.random_state,
        n_test_splits=3 if args.synthetic_demo else args.n_test_splits,
        n_cv_splits=3 if args.synthetic_demo else args.n_cv_splits,
        inner_splits=2 if args.synthetic_demo else args.inner_splits,
        tuning_grid=fast_grid,
        repeated_seeds=(42, 142) if args.synthetic_demo else (42, 142, 242),
        repeated_n_splits=3 if args.synthetic_demo else 5,
    )
    sel = res["model_selection"]
    ho = res["locked_test_evaluation"]["combined"]
    adj = res["locked_test_evaluation"]["adjacent_errors"]
    print(
        f"11B Selected (1-SE rule): {sel['selected_candidate']} "
        f"(strongest={sel['strongest_candidate']} macro_f1={sel['strongest_macro_f1_mean']:.4f}, "
        f"threshold={sel['one_se_threshold']:.4f})"
    )
    n_ho = res["locked_test_evaluation"]["held_out_rows_locked_test"]
    print(
        f"11B Single Locked Test ({n_ho} rows): "
        f"acc={ho['accuracy']:.4f}, macro_f1={ho['macro_f1']:.4f}, "
        f"bal_acc={ho['balanced_accuracy']:.4f}, "
        f"adjacent_errors={adj['adjacent_errors']}/{adj['total_errors']} "
        f"({adj['adjacent_share_of_errors_pct']:.2f}%)"
    )
    print(f"Artifacts saved under: {args.output_dir} (11b_results.json, MODEL_CARD.md)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
