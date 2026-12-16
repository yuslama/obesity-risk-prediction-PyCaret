"""Sanitized Markdown model card generator for the 11B obesity classification audit."""

from __future__ import annotations

from typing import Any

SHORT_LABELS = {
    "Insufficient_Weight": "IW",
    "Normal_Weight": "NW",
    "Overweight_Level_I": "OW1",
    "Overweight_Level_II": "OW2",
    "Obesity_Type_I": "OB1",
    "Obesity_Type_II": "OB2",
    "Obesity_Type_III": "OB3",
}


def _format_cm_table(cm_block: dict[str, Any]) -> list[str]:
    labels: list[str] = cm_block["labels"]
    matrix: list[list[int]] = cm_block["matrix"]
    short = [SHORT_LABELS.get(lbl, lbl) for lbl in labels]
    lines = [
        "| True \\ Pred | " + " | ".join(short) + " | Support |",
        "|---|" + "|".join(["---:"] * len(short)) + "|---:|",
    ]
    for lbl, row in zip(labels, matrix, strict=True):
        s_lbl = f"`{lbl}` ({SHORT_LABELS.get(lbl, lbl)})"
        lines.append(
            f"| {s_lbl} | " + " | ".join(f"{val:,}" for val in row) + f" | {sum(row):,} |"
        )
    return lines


def render_model_card(results: dict[str, Any]) -> str:
    """Render a sanitized Markdown model card separating historical, dev CV, and held-out runs."""
    meta = results["metadata"]
    sel = results["model_selection"]
    holdout = results["locked_test_evaluation"]
    hc = holdout["combined"]
    hadj = holdout["adjacent_errors"]
    prov = results["provenance_summary"]
    ablations = results["feature_ablations"]
    rep = results["repeated_grouped_cv"]
    shift = results["source_shift_audit"]

    lines: list[str] = [
        "# Model Card — Obesity Risk Classification Audit (11B)",
        "",
        "## 1. Model Overview & Intended Scope",
        "",
        f"- **Selected model (1-SE rule on dev CV):** `{sel['selected_candidate']}` "
        f"(family: `{sel['selected_model_family']}`, feature set: `{sel['selected_feature_set']}`)",
        f"- **Source repository revision:** `{meta['source_revision']}`",
        f"- **Protocol:** `{meta['protocol']}` (`random_state={meta['random_state']}`)",
        f"- **Environment:** Python `{meta['library_versions']['python']}`, "
        f"numpy `{meta['library_versions']['numpy']}`, "
        f"pandas `{meta['library_versions']['pandas']}`, "
        f"scikit-learn `{meta['library_versions']['scikit_learn']}`, "
        f"xgboost `{meta['library_versions']['xgboost']}`",
        "- **Intended use:** Educational ML audit benchmark only.",
        "- **Out of scope:** Not validated for clinical diagnosis, patient risk scoring, "
        "medical triage, or deployment. Never fit on or score ground-truth accuracy from "
        "unlabeled `test.csv`.",
        "",
        "## 2. Data Provenance & Split Accounting",
        "",
        f"- Combined labeled inputs before exclusions: **{prov['competition_s4e2_rows']:,}** "
        f"(`competition_s4e2`) + **{prov['original_uci_rows']:,}** (`original_uci`) = "
        f"**{prov['combined_labeled_rows_before_exclusions']:,}** rows (`0` nulls).",
        f"- Quarantined contradictory-label exact feature groups: "
        f"**{prov['quarantined_conflicting_label_groups']}** groups "
        f"(**{prov['quarantined_conflicting_label_rows']}** rows) excluded before splitting.",
        f"- Modeling rows: **{prov['modeling_rows_after_conflict_exclusion']:,}** "
        f"(**{prov['modeling_unique_feature_groups']:,}** exact feature groups).",
        f"- Dev partition (10-fold grouped CV): **{holdout['train_rows_dev']:,}** rows "
        f"(SHA-256 `{meta['dev_row_ids_sha256'][:16]}...`).",
        f"- Locked test partition (evaluated once after selection): "
        f"**{holdout['held_out_rows_locked_test']:,}** rows "
        f"(SHA-256 `{holdout['locked_test_row_ids_sha256'][:16]}...`).",
        "- Unlabeled competition `test.csv` (`13,840` rows) was never used for fitting/selection.",
        "",
        "## 3. Historical Reference vs Revised Protocol (T4)",
        "",
        "- **Historical stored notebook (`65570391`, un-grouped random 10-fold PyCaret CV, "
        "no conflict quarantine):** Tuned XGBoost mean accuracy `0.9136` (SD `0.0094`), "
        "Logistic Regression `0.8689`, Dummy `0.1911`.",
        "- **Revised 11B protocol (grouped 10-fold dev CV, fold-local preprocessing, "
        "nested fold-local XGBoost tuning):**",
        "",
        (
            "| Candidate | Complexity | Dev CV Macro-F1 (SE) | Dev CV Balanced Acc "
            "| Dev CV Accuracy | Within 1 SE |"
        ),
        "|---|---:|---:|---:|---:|---|",
    ]

    for cand in sel["candidates"]:
        within = "Yes" if cand["within_one_se"] else "No"
        lines.append(
            f"| `{cand['name']}` | {cand['complexity_rank']} | "
            f"`{cand['macro_f1_mean']:.4f}` (`{cand['macro_f1_se']:.4f}`) | "
            f"`{cand['balanced_accuracy_mean']:.4f}` | "
            f"`{cand['accuracy_mean']:.4f}` | {within} |"
        )

    lines.extend(
        [
            "",
            f"- **1-SE Selection Decision:** Strongest dev-CV macro-F1 is "
            f"`{sel['strongest_candidate']}` (`{sel['strongest_macro_f1_mean']:.4f}` "
            f"± `{sel['strongest_macro_f1_se']:.4f}` SE, threshold "
            f"`{sel['one_se_threshold']:.4f}`). "
            f"Selected simplest qualifying model: **`{sel['selected_candidate']}`**.",
            "",
            "## 4. Feature Ablation Audit — Weight, Height & Derived BMI (R4, Dev CV Only)",
            "",
            (
                "| Feature Set | Model | Dev CV Macro-F1 (SE) | Dev CV Balanced Acc "
                "| Dev CV Accuracy | Adjacent Error Share |"
            ),
            "|---|---|---:|---:|---:|---:|",
        ]
    )

    for entry in ablations:
        fs = entry["cv_fold_summary"]
        adj_pct = entry["oof_adjacent_errors"]["adjacent_share_of_errors_pct"]
        lines.append(
            f"| `{entry['feature_set']}` | `{entry['model_name']}` | "
            f"`{fs['macro_f1']['mean']:.4f}` (`{fs['macro_f1']['se']:.4f}`) | "
            f"`{fs['balanced_accuracy']['mean']:.4f}` | "
            f"`{fs['accuracy']['mean']:.4f}` | `{adj_pct:.2f}%` |"
        )

    lines.extend(
        [
            "",
            "## 5. Repeated Grouped CV Stability & Source-Shift Sensitivity (Dev Only)",
            "",
            f"- Repeated grouped CV (`{len(rep['seeds'])}x{rep['n_splits']}` = "
            f"`{len(rep['seeds']) * rep['n_splits']}` folds):",
        ]
    )
    for m_name, m_stats in rep["models"].items():
        lines.append(
            f"  - `{m_name}` (`{m_stats['feature_set']}`): macro-F1 "
            f"`{m_stats['macro_f1']['mean']:.4f}` (SD `{m_stats['macro_f1']['std']:.4f}`), "
            f"balanced acc `{m_stats['balanced_accuracy']['mean']:.4f}`"
        )

    lines.append("- Cross-source transfer on dev:")
    for m_name, cs in shift["cross_source_transfer"].items():
        co = cs["train_competition_eval_original"]
        oc = cs["train_original_eval_competition"]
        lines.append(
            f"  - `{m_name}`: `competition -> original` macro-F1 `{co['macro_f1']:.4f}` "
            f"(acc `{co['accuracy']:.4f}`); `original -> competition` macro-F1 "
            f"`{oc['macro_f1']:.4f}` (acc `{oc['accuracy']:.4f}`)"
        )

    lines.extend(
        [
            "",
            "## 6. Single Held-Out Locked Test Result (Evaluated Once After Selection)",
            "",
            f"- **Model:** `{holdout['selected_model_name']}` (`{holdout['feature_set']}`), "
            f"refitted on all `{holdout['train_rows_dev']:,}` dev rows and scored once on "
            f"`{holdout['held_out_rows_locked_test']:,}` locked test rows.",
            f"- **Locked Test Metrics:** Accuracy **`{hc['accuracy']:.4f}`**, "
            f"Macro-F1 **`{hc['macro_f1']:.4f}`**, Weighted-F1 **`{hc['weighted_f1']:.4f}`**, "
            f"Balanced Accuracy **`{hc['balanced_accuracy']:.4f}`**.",
            f"- **Missing Support Labels (T3):** `{hc['missing_support_labels']}`",
            f"- **Unseen Holdout Categories Handled (T2):** "
            f"`{holdout['unseen_holdout_categories_handled']}`",
            "",
            "### Held-Out Per-Source Breakdown",
            "",
            "| Source | Support | Accuracy | Macro-F1 | Balanced Acc |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for src, sm in holdout["by_source"].items():
        lines.append(
            f"| `{src}` | {sm['n_samples']:,} | `{sm['accuracy']:.4f}` | "
            f"`{sm['macro_f1']:.4f}` | `{sm['balanced_accuracy']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "### Held-Out Per-Class Precision, Recall, F1 & Support",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for lbl in hc["confusion_matrix"]["labels"]:
        pc = hc["per_class"][lbl]
        lines.append(
            f"| `{lbl}` | `{pc['precision']:.4f}` | `{pc['recall']:.4f}` | "
            f"`{pc['f1']:.4f}` | {pc['support']:,} |"
        )

    lines.extend(
        [
            "",
            f"### Held-Out 7x7 Confusion Matrix (Total = `{hc['confusion_matrix']['total']:,}`)",
            "",
            *_format_cm_table(hc["confusion_matrix"]),
            "",
            "### Adjacent-Class Error Breakdown (Held-Out)",
            "",
            f"- Total errors: **`{hadj['total_errors']:,}`** / `{hadj['total_samples']:,}` "
            f"(error rate `{hadj['error_rate']:.4f}`).",
            f"- Adjacent ordinal errors (`|Δ| = 1`): **`{hadj['adjacent_errors']:,}`** "
            f"(**`{hadj['adjacent_share_of_errors_pct']:.2f}%`** of all errors); "
            f"non-adjacent (`|Δ| >= 2`): `{hadj['non_adjacent_errors']:,}`.",
        ]
    )

    if hadj["top_confused_pairs"]:
        lines.append("- Top confused pairs:")
        for pair in hadj["top_confused_pairs"][:5]:
            adj_tag = "adjacent" if pair["is_adjacent"] else f"dist={pair['ordinal_distance']}"
            lines.append(
                f"  - `{pair['true_class']}` -> `{pair['predicted_class']}`: "
                f"`{pair['count']}` errors (`{pair['share_of_errors_pct']:.2f}%`, {adj_tag})"
            )

    top_exp = holdout.get("top_error_bmi_explanation")
    if top_exp and top_exp["misclassified_rows"].get("count", 0) > 0:
        mr = top_exp["misclassified_rows"]
        tc = top_exp["true_class_correctly_classified"]
        pc = top_exp["predicted_class_correctly_classified"]
        lines.append(
            f"- **Explained top error (`{top_exp['pair']}`):** Misclassified rows "
            f"(`n={mr['count']}`, by source `{top_exp['misclassified_by_source']}`) have median "
            f"BMI `{mr['bmi_median']}` (p10–p90 `{mr['bmi_p10']}–{mr['bmi_p90']}`), sitting "
            f"directly in the overlap band between correctly classified "
            f"`{top_exp['pair'].split(' -> ')[0]}` (median BMI `{tc.get('bmi_median')}`) and "
            f"`{top_exp['pair'].split(' -> ')[1]}` (median BMI `{pc.get('bmi_median')}`)."
        )

    lines.extend(
        [
            "",
            "## 7. Limitations & Reproducibility",
            "",
            "- Both `original_uci` (~77% published Weka SMOTE) and `competition_s4e2` (synthetic "
            "deep-learning table trained on `original_uci`) are heavily synthetic; cross-source "
            "proximity prevents claiming independent clinical generalization.",
            "- Body measurements (`Weight`, `Height`, and derived `BMI`) dominate label "
            "predictability because `NObeyesdad` was originally derived from BMI thresholds.",
            "- **Reproduce full 11B run (requires local CSVs):**",
            "  ```bash",
            (
                "  PYTHONPATH=src .venv/bin/python -m obesity_audit.cli run-11b "
                "--output-dir outputs/11b"
            ),
            "  ```",
            "- **Reproduce offline with synthetic schema fixture (no raw CSVs required):**",
            "  ```bash",
            (
                "  PYTHONPATH=src .venv/bin/python -m obesity_audit.cli run-11b "
                "--synthetic-demo --output-dir outputs/11b_synthetic"
            ),
            "  ```",
            "",
        ]
    )
    return "\n".join(lines)
