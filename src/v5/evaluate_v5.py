import os
import sys
import glob
import argparse
import warnings
warnings.filterwarnings("ignore")

import yaml
import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
from sklearn.preprocessing import label_binarize

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
sys.path.insert(0, CURRENT_DIR)

from dataset_v5 import verify_and_load_master_split_v5, fit_train_only_scaler_v5, parse_clinical_dataframe_v5
from models_v5 import BRSETClassifierV5, ImageOnlyResNet50V5, TabularOnlyFTTransformerV5
from train_experiment_v5 import (
    build_or_open_image_cache,
    FastMmapBRSETDatasetV5,
    compute_detailed_metrics,
)

# =============================================================================
# UNIFIED MANUSCRIPT PALETTE & STYLE (MATCHED TO FIG. 1 & FIG. 2)
# =============================================================================
CLASS_NAMES = ["Normal", "NPDR", "PDR"]
CLASS_COLORS = ["#264653", "#D97724", "#8B2F35"]  # Deep Slate-Teal, Rich Amber, Deep Crimson

MODEL_ORDER = ["ssl_v5", "sup_mm", "weighted_rn50", "ssl_concat", "vanilla_rn50", "tab_only"]
MODEL_LABELS = {
    "ssl_v5": "Multimodal SSL (Proposed)",
    "sup_mm": "Supervised Multimodal (No SSL)",
    "weighted_rn50": "Weighted ResNet-50 (Image-Only)",
    "ssl_concat": "SSL + Simple Concat",
    "vanilla_rn50": "Vanilla ResNet-50 (Unweighted)",
    "tab_only": "FT-Transformer (Tabular-Only)",
}
MODEL_COLORS = {
    "ssl_v5": "#1F4E79",        # Deep Navy-Blue
    "sup_mm": "#D96B27",        # Burnt Orange
    "weighted_rn50": "#2E8B57", # Forest Green
    "ssl_concat": "#7A5195",    # Plum Purple
    "vanilla_rn50": "#64748B",  # Slate Gray
    "tab_only": "#A63A3A",      # Crimson
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 1.0,
    "axes.titlecolor": "#0F172A",
    "axes.labelcolor": "#0F172A",
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "axes.grid": True,
    "grid.color": "#CBD5E1",
    "grid.alpha": 0.45,
    "grid.linestyle": "--",
    "legend.frameon": False,
    "svg.fonttype": "path",
    "savefig.bbox": "tight",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})


def save_pub_figure(fig, orig_dir: str, orig_stem: str, ms_dir: str = None, ms_stem: str = None, dpi: int = 500):
    """Save figure to original output dir (PNG/PDF) and unified manuscript_figures dir (PNG 500dpi + SVG + PDF)."""
    os.makedirs(orig_dir, exist_ok=True)
    fig.savefig(os.path.join(orig_dir, f"{orig_stem}.png"), dpi=dpi, facecolor="#FFFFFF")
    fig.savefig(os.path.join(orig_dir, f"{orig_stem}.pdf"), facecolor="#FFFFFF")
    if ms_dir and ms_stem:
        os.makedirs(ms_dir, exist_ok=True)
        fig.savefig(os.path.join(ms_dir, f"{ms_stem}.png"), dpi=dpi, facecolor="#FFFFFF")
        fig.savefig(os.path.join(ms_dir, f"{ms_stem}.svg"), format="svg", facecolor="#FFFFFF")
        fig.savefig(os.path.join(ms_dir, f"{ms_stem}.pdf"), facecolor="#FFFFFF")


def resolve_project_path(rel_path: str) -> str:
    return rel_path if os.path.isabs(rel_path) else os.path.join(PROJECT_ROOT, rel_path)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_true), 1)
    for i in range(n_bins):
        if i == 0:
            in_bin = (confidences >= bins[i]) & (confidences <= bins[i + 1])
        else:
            in_bin = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if np.any(in_bin):
            ece += (in_bin.sum() / n) * abs(float(accuracies[in_bin].mean()) - float(confidences[in_bin].mean()))
    return float(ece)


def compute_extended_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict:
    m = compute_detailed_metrics(y_true, y_prob, y_pred)
    cm = m["cm"]
    y_ref_true = (y_true > 0).astype(np.int64)
    y_ref_pred = (y_pred > 0).astype(np.int64)
    y_ref_prob = np.clip(1.0 - y_prob[:, 0], 0.0, 1.0)

    tp = int(np.sum((y_ref_true == 1) & (y_ref_pred == 1)))
    fn = int(np.sum((y_ref_true == 1) & (y_ref_pred == 0)))
    fp = int(np.sum((y_ref_true == 0) & (y_ref_pred == 1)))
    tn = int(np.sum((y_ref_true == 0) & (y_ref_pred == 0)))

    m["ece"] = compute_ece(y_true, y_prob)
    m["ref_sens"] = float(tp / max(tp + fn, 1))
    m["ref_spec"] = float(tn / max(tn + fp, 1))
    m["ref_f1"] = float(2 * tp / max(2 * tp + fp + fn, 1))
    m["ref_auroc"] = float(roc_auc_score(y_ref_true, y_ref_prob)) if len(np.unique(y_ref_true)) == 2 else np.nan
    m["pdr_missed_as_normal"] = int(cm[2, 0])
    m["pdr_total"] = int(cm[2, :].sum())
    m["pdr_miss_rate"] = float(cm[2, 0] / max(cm[2, :].sum(), 1))
    return m


def exact_mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray):
    ca = pred_a == y_true
    cb = pred_b == y_true
    b = int(np.sum(ca & (~cb)))
    c = int(np.sum((~ca) & cb))
    n_disc = b + c
    if n_disc == 0:
        return b, c, 1.0
    p_val = float(stats.binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return b, c, p_val


def safe_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    uniq = np.unique(y_true)
    if len(uniq) == 3:
        return float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    if len(uniq) == 2:
        pos_cls = uniq[1]
        return float(roc_auc_score((y_true == pos_cls).astype(int), y_prob[:, pos_cls]))
    return np.nan


def safe_auprc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    uniq = np.unique(y_true)
    if len(uniq) == 3:
        y_oh = label_binarize(y_true, classes=[0, 1, 2])
        return float(average_precision_score(y_oh, y_prob, average="macro"))
    if len(uniq) == 2:
        pos_cls = uniq[1]
        return float(average_precision_score((y_true == pos_cls).astype(int), y_prob[:, pos_cls]))
    return np.nan


def discover_predictions(exp_root: str):
    """Returns nested dict: preds[model][pct][seed] = npz_dict."""
    preds = {}
    for model_dir in sorted(glob.glob(os.path.join(exp_root, "*"))):
        if not os.path.isdir(model_dir):
            continue
        model_name = os.path.basename(model_dir)
        for pct_dir in sorted(glob.glob(os.path.join(model_dir, "percent_*"))):
            pct_str = os.path.basename(pct_dir).replace("percent_", "")
            try:
                pct = float(pct_str)
            except ValueError:
                continue
            for npz_file in sorted(glob.glob(os.path.join(pct_dir, "predictions_*.npz"))):
                base = os.path.basename(npz_file)
                seed_str = base.split("_seed_")[-1].replace(".npz", "")
                try:
                    seed = int(seed_str)
                except ValueError:
                    continue
                data = dict(np.load(npz_file, allow_pickle=True))
                preds.setdefault(model_name, {}).setdefault(pct, {})[seed] = data
    return preds


def patient_cluster_bootstrap(
    y_true: np.ndarray,
    patient_ids: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray = None,
    n_boot: int = 2000,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    uniq_pats = np.unique(patient_ids)
    pat_to_idx = {p: np.where(patient_ids == p)[0] for p in uniq_pats}
    n_pats = len(uniq_pats)

    pred_a = np.argmax(prob_a, axis=1)
    pred_b = np.argmax(prob_b, axis=1) if prob_b is not None else None
    y_oh = label_binarize(y_true, classes=[0, 1, 2])

    keys = ["macro_f1", "auroc", "auprc", "brier", "pdr_f1"]
    vals_a = {k: [] for k in keys}
    diffs = {k: [] for k in keys} if prob_b is not None else None

    for _ in range(n_boot):
        sampled_pats = rng.choice(uniq_pats, size=n_pats, replace=True)
        idx = np.concatenate([pat_to_idx[p] for p in sampled_pats])
        yt = y_true[idx]
        if len(np.unique(yt)) < 3:
            continue
        pa = prob_a[idx]
        ya = pred_a[idx]
        oh = y_oh[idx]

        f1_a = f1_score(yt, ya, average="macro", zero_division=0)
        f1_a_cls = f1_score(yt, ya, average=None, labels=[0, 1, 2], zero_division=0)
        auc_a = roc_auc_score(yt, pa, multi_class="ovr", average="macro")
        ap_a = average_precision_score(oh, pa, average="macro")
        br_a = float(np.mean(np.sum((pa - oh) ** 2, axis=1)))

        vals_a["macro_f1"].append(f1_a)
        vals_a["auroc"].append(auc_a)
        vals_a["auprc"].append(ap_a)
        vals_a["brier"].append(br_a)
        vals_a["pdr_f1"].append(float(f1_a_cls[2]))

        if prob_b is not None:
            pb = prob_b[idx]
            yb = pred_b[idx]
            f1_b = f1_score(yt, yb, average="macro", zero_division=0)
            f1_b_cls = f1_score(yt, yb, average=None, labels=[0, 1, 2], zero_division=0)
            auc_b = roc_auc_score(yt, pb, multi_class="ovr", average="macro")
            ap_b = average_precision_score(oh, pb, average="macro")
            br_b = float(np.mean(np.sum((pb - oh) ** 2, axis=1)))

            diffs["macro_f1"].append(f1_a - f1_b)
            diffs["auroc"].append(auc_a - auc_b)
            diffs["auprc"].append(ap_a - ap_b)
            diffs["brier"].append(br_a - br_b)
            diffs["pdr_f1"].append(float(f1_a_cls[2] - f1_b_cls[2]))

    out = {}
    for k in keys:
        arr = np.asarray(vals_a[k], dtype=np.float64)
        out[f"{k}_mean"] = float(np.mean(arr))
        out[f"{k}_ci_low"] = float(np.percentile(arr, 2.5))
        out[f"{k}_ci_high"] = float(np.percentile(arr, 97.5))
        if diffs is not None:
            d = np.asarray(diffs[k], dtype=np.float64)
            p_two = float(2.0 * min(np.mean(d <= 0.0), np.mean(d >= 0.0)))
            out[f"delta_{k}_mean"] = float(np.mean(d))
            out[f"delta_{k}_ci_low"] = float(np.percentile(d, 2.5))
            out[f"delta_{k}_ci_high"] = float(np.percentile(d, 97.5))
            out[f"delta_{k}_p"] = min(p_two, 1.0)
    return out


def compute_main_tables(preds: dict):
    per_seed_rows = []
    for model in sorted(preds.keys(), key=lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else 99):
        for pct in sorted(preds[model].keys()):
            for seed in sorted(preds[model][pct].keys()):
                d = preds[model][pct][seed]
                yt = d["y_true"]
                yp = d["y_prob"]
                for mode, pred_key in [("Standard_Argmax", "y_pred_std"), ("Calibrated_Threshold", "y_pred_cal")]:
                    m = compute_extended_metrics(yt, yp, d[pred_key])
                    per_seed_rows.append({
                        "model": model,
                        "label_percent": pct,
                        "seed": seed,
                        "eval_mode": mode,
                        "acc": m["acc"],
                        "macro_f1": m["macro_f1"],
                        "auroc": m["auroc"],
                        "auprc": m["auprc"],
                        "brier": m["brier"],
                        "ece": m["ece"],
                        "f1_normal": float(m["f1_cls"][0]),
                        "f1_npdr": float(m["f1_cls"][1]),
                        "f1_pdr": float(m["f1_cls"][2]),
                        "rec_normal": float(m["rec_cls"][0]),
                        "rec_npdr": float(m["rec_cls"][1]),
                        "rec_pdr": float(m["rec_cls"][2]),
                        "spec_normal": float(m["spec_cls"][0]),
                        "spec_npdr": float(m["spec_cls"][1]),
                        "spec_pdr": float(m["spec_cls"][2]),
                        "prec_npdr": float(m["prec_cls"][1]),
                        "prec_pdr": float(m["prec_cls"][2]),
                        "auroc_npdr": float(m["auroc_cls"][1]),
                        "auroc_pdr": float(m["auroc_cls"][2]),
                        "auprc_npdr": float(m["auprc_cls"][1]),
                        "auprc_pdr": float(m["auprc_cls"][2]),
                        "ref_sens": m["ref_sens"],
                        "ref_spec": m["ref_spec"],
                        "ref_f1": m["ref_f1"],
                        "ref_auroc": m["ref_auroc"],
                        "pdr_missed_as_normal": m["pdr_missed_as_normal"],
                        "pdr_miss_rate": m["pdr_miss_rate"],
                    })

    per_seed_df = pd.DataFrame(per_seed_rows)
    if per_seed_df.empty:
        return per_seed_df, pd.DataFrame()

    metric_cols = [c for c in per_seed_df.columns if c not in ("model", "label_percent", "seed", "eval_mode")]
    agg_rows = []
    for (model, pct, mode), grp in per_seed_df.groupby(["model", "label_percent", "eval_mode"], sort=False):
        row = {"model": model, "label_percent": pct, "eval_mode": mode, "n_seeds": len(grp)}
        for col in metric_cols:
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else np.nan
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        agg_rows.append(row)
    agg_df = pd.DataFrame(agg_rows)
    return per_seed_df, agg_df


def compute_pairwise_seed_stats(per_seed_df: pd.DataFrame, preds: dict):
    rows = []
    if per_seed_df.empty or "ssl_v5" not in preds:
        return pd.DataFrame()

    std_df = per_seed_df[per_seed_df["eval_mode"] == "Standard_Argmax"]
    baselines = [m for m in ["sup_mm", "weighted_rn50", "ssl_concat", "vanilla_rn50", "tab_only"] if m in preds]

    for pct in sorted(preds["ssl_v5"].keys()):
        for base in baselines:
            if pct not in preds[base]:
                continue
            common_seeds = sorted(set(preds["ssl_v5"][pct].keys()) & set(preds[base][pct].keys()))
            if not common_seeds:
                continue

            sub_a = std_df[(std_df["model"] == "ssl_v5") & (std_df["label_percent"] == pct) & (std_df["seed"].isin(common_seeds))].sort_values("seed")
            sub_b = std_df[(std_df["model"] == base) & (std_df["label_percent"] == pct) & (std_df["seed"].isin(common_seeds))].sort_values("seed")

            for metric in ["macro_f1", "auroc", "auprc", "brier", "f1_npdr", "f1_pdr", "pdr_miss_rate"]:
                va = sub_a[metric].to_numpy(dtype=np.float64)
                vb = sub_b[metric].to_numpy(dtype=np.float64)
                diff = va - vb
                mean_d = float(np.mean(diff))
                sd_d = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
                cohen_d = float(mean_d / sd_d) if sd_d > 1e-12 else np.nan

                if len(diff) >= 2 and sd_d > 1e-12:
                    t_stat, t_p = stats.ttest_rel(va, vb)
                    try:
                        _, w_p = stats.wilcoxon(diff)
                    except ValueError:
                        w_p = 1.0
                else:
                    t_stat, t_p, w_p = np.nan, np.nan, np.nan

                rows.append({
                    "label_percent": pct,
                    "comparison": f"ssl_v5_vs_{base}",
                    "metric": metric,
                    "n_seeds": len(common_seeds),
                    "ssl_mean": float(np.mean(va)),
                    "base_mean": float(np.mean(vb)),
                    "delta_mean": mean_d,
                    "delta_std": sd_d,
                    "cohen_d": cohen_d,
                    "paired_t_p": float(t_p) if np.isfinite(t_p) else np.nan,
                    "wilcoxon_p": float(w_p) if np.isfinite(w_p) else np.nan,
                })
    return pd.DataFrame(rows)


def compute_bootstrap_and_mcnemar(preds: dict, n_boot: int = 2000):
    rows = []
    if "ssl_v5" not in preds:
        return pd.DataFrame()

    for pct in sorted(preds["ssl_v5"].keys()):
        ssl_seeds = sorted(preds["ssl_v5"][pct].keys())
        yt = preds["ssl_v5"][pct][ssl_seeds[0]]["y_true"]
        pats = preds["ssl_v5"][pct][ssl_seeds[0]]["patient_ids"]
        prob_ssl = np.mean([preds["ssl_v5"][pct][s]["y_prob"] for s in ssl_seeds], axis=0)

        ci_self = patient_cluster_bootstrap(yt, pats, prob_ssl, None, n_boot=n_boot, seed=42)
        rows.append({"label_percent": pct, "comparison": "ssl_v5_ensemble", "n_seeds": len(ssl_seeds), "mcnemar_b": np.nan, "mcnemar_c": np.nan, "mcnemar_p": np.nan, **ci_self})

        for base in ["sup_mm", "weighted_rn50", "ssl_concat", "vanilla_rn50"]:
            if base not in preds or pct not in preds[base]:
                continue
            common_seeds = sorted(set(ssl_seeds) & set(preds[base][pct].keys()))
            if not common_seeds:
                continue
            pa = np.mean([preds["ssl_v5"][pct][s]["y_prob"] for s in common_seeds], axis=0)
            pb = np.mean([preds[base][pct][s]["y_prob"] for s in common_seeds], axis=0)
            b_cnt, c_cnt, mc_p = exact_mcnemar(yt, np.argmax(pa, axis=1), np.argmax(pb, axis=1))
            boot = patient_cluster_bootstrap(yt, pats, pa, pb, n_boot=n_boot, seed=42)
            rows.append({
                "label_percent": pct,
                "comparison": f"ssl_v5_vs_{base}",
                "n_seeds": len(common_seeds),
                "mcnemar_b": b_cnt,
                "mcnemar_c": c_cnt,
                "mcnemar_p": mc_p,
                **boot,
            })
    return pd.DataFrame(rows)


def compute_subgroup_analysis(preds: dict, test_df: pd.DataFrame):
    rows = []
    cam_vals = test_df["camera"].astype(str).values
    raw_tab, _, _, has_comorb = parse_clinical_dataframe_v5(test_df)
    dm_vals = raw_tab[:, 2]

    subgroups = {
        "All_Test": np.ones(len(test_df), dtype=bool),
        "History_Recorded": has_comorb,
        "History_Unrecorded": ~has_comorb,
        "Diabetes_Known_Yes": (~np.isnan(dm_vals)) & (dm_vals > 0.5),
        "Diabetes_Known_No": (~np.isnan(dm_vals)) & (dm_vals < 0.5),
        "Diabetes_Unknown_NaN": np.isnan(dm_vals),
        "Camera_Canon_CR": cam_vals == "Canon CR",
        "Camera_NIKON_NF5050": cam_vals == "NIKON NF5050",
    }

    for pct in [100.0, 10.0, 1.0]:
        for model in ["ssl_v5", "sup_mm", "weighted_rn50"]:
            if model not in preds or pct not in preds[model]:
                continue
            seeds = sorted(preds[model][pct].keys())
            for sg_name, sg_mask in subgroups.items():
                if sg_mask.sum() < 10:
                    continue
                f1s, aucs, aps, accs, briers = [], [], [], [], []
                for s in seeds:
                    d = preds[model][pct][s]
                    assert np.array_equal(d["patient_ids"], test_df["patient_id"].values), "Test split alignment mismatch!"
                    yt = d["y_true"][sg_mask]
                    yp = d["y_prob"][sg_mask]
                    yd = d["y_pred_std"][sg_mask]
                    present = np.unique(yt)
                    f1s.append(float(f1_score(yt, yd, labels=present, average="macro", zero_division=0)))
                    aucs.append(safe_auroc(yt, yp))
                    aps.append(safe_auprc(yt, yp))
                    accs.append(float(accuracy_score(yt, yd)))
                    y_oh = label_binarize(yt, classes=[0, 1, 2])
                    briers.append(float(np.mean(np.sum((yp - y_oh) ** 2, axis=1))))

                yt0 = preds[model][pct][seeds[0]]["y_true"][sg_mask]
                rows.append({
                    "label_percent": pct,
                    "model": model,
                    "subgroup": sg_name,
                    "n_images": int(sg_mask.sum()),
                    "n_npdr": int((yt0 == 1).sum()),
                    "n_pdr": int((yt0 == 2).sum()),
                    "n_seeds": len(seeds),
                    "macro_f1_mean": float(np.nanmean(f1s)),
                    "macro_f1_std": float(np.nanstd(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
                    "auroc_mean": float(np.nanmean(aucs)),
                    "auroc_std": float(np.nanstd(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
                    "auprc_mean": float(np.nanmean(aps)),
                    "auprc_std": float(np.nanstd(aps, ddof=1)) if len(aps) > 1 else 0.0,
                    "acc_mean": float(np.nanmean(accs)),
                    "brier_mean": float(np.nanmean(briers)),
                })
    return pd.DataFrame(rows)


def compute_gate_residual_analysis(preds: dict):
    rows = []
    for model in ["ssl_v5", "sup_mm"]:
        if model not in preds:
            continue
        for pct in sorted(preds[model].keys()):
            gates, f1_vis, f1_full, auc_vis, auc_full, rescued, harmed = [], [], [], [], [], [], []
            for s in sorted(preds[model][pct].keys()):
                d = preds[model][pct][s]
                if "vis_logits" not in d or "gate" not in d:
                    continue
                yt = d["y_true"]
                vis_l = d["vis_logits"]
                vis_p = np.exp(vis_l - vis_l.max(axis=1, keepdims=True))
                vis_p /= vis_p.sum(axis=1, keepdims=True)
                pred_v = np.argmax(vis_p, axis=1)
                pred_f = d["y_pred_std"]

                gates.append(d["gate"])
                f1_vis.append(float(f1_score(yt, pred_v, average="macro", zero_division=0)))
                f1_full.append(float(f1_score(yt, pred_f, average="macro", zero_division=0)))
                auc_vis.append(float(roc_auc_score(yt, vis_p, multi_class="ovr", average="macro")))
                auc_full.append(float(roc_auc_score(yt, d["y_prob"], multi_class="ovr", average="macro")))
                rescued.append(int(np.sum((pred_v != yt) & (pred_f == yt))))
                harmed.append(int(np.sum((pred_v == yt) & (pred_f != yt))))

            if not gates:
                continue
            g_arr = np.asarray(gates, dtype=np.float64)
            rows.append({
                "model": model,
                "label_percent": pct,
                "n_seeds": len(gates),
                "gate_normal_mean": float(g_arr[:, 0].mean()),
                "gate_npdr_mean": float(g_arr[:, 1].mean()),
                "gate_pdr_mean": float(g_arr[:, 2].mean()),
                "vis_only_f1_mean": float(np.mean(f1_vis)),
                "full_mm_f1_mean": float(np.mean(f1_full)),
                "delta_f1_mm_minus_vis": float(np.mean(np.array(f1_full) - np.array(f1_vis))),
                "vis_only_auroc_mean": float(np.mean(auc_vis)),
                "full_mm_auroc_mean": float(np.mean(auc_full)),
                "delta_auroc_mm_minus_vis": float(np.mean(np.array(auc_full) - np.array(auc_vis))),
                "mean_cases_rescued_by_mm": float(np.mean(rescued)),
                "mean_cases_harmed_by_mm": float(np.mean(harmed)),
            })
    return pd.DataFrame(rows)


@torch.no_grad()
def run_missing_modality_stress_test(config: dict, full_df: pd.DataFrame, scaler, exp_root: str, device):
    rows = []
    ds_cfg = config["dataset"]
    img_size = int(ds_cfg["finetune_image_size"])
    eval_bs = int(config["finetuning"].get("eval_batch_size", 64))
    img_dir = resolve_project_path(ds_cfg["img_dir"])
    cache_npy = resolve_project_path(ds_cfg.get("image_cache_npy", "data/processed/brset_224_uint8.npy"))
    img_mmap = build_or_open_image_cache(full_df, img_dir, cache_npy, img_size=img_size)

    test_global_idx = full_df.index[full_df["split"] == "test"].to_numpy()
    test_df = full_df.iloc[test_global_idx].reset_index(drop=True)
    test_ds = FastMmapBRSETDatasetV5(test_df, test_global_idx, img_mmap, scaler, is_train=False, modality_dropout_p=0.0)
    test_loader = DataLoader(test_ds, batch_size=eval_bs, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    regimes = [
        "0_Observed_RealWorld",
        "1_Drop_50pct_Observed",
        "2_Demographics_Only_AgeSex",
        "3_100pct_Missing_ImageOnly",
    ]
    use_amp = device.type == "cuda"

    for model_type in ["ssl_v5", "sup_mm", "ssl_concat"]:
        pct_dir = os.path.join(exp_root, model_type, "percent_100")
        ckpts = sorted(glob.glob(os.path.join(pct_dir, f"best_{model_type}_p100_seed_*.pth")))
        if not ckpts:
            continue
        fusion_mode = "simple_concat" if model_type == "ssl_concat" else "full"
        model = BRSETClassifierV5(config, fusion_mode=fusion_mode, pretrained_vision=False).to(device)

        regime_scores = {r: {"f1": [], "auroc": [], "auprc": [], "brier": [], "pdr_f1": []} for r in regimes}

        for ckpt_path in tqdm(ckpts, desc=f"Missing-Modality Stress [{model_type}]"):
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model.eval()

            for r in regimes:
                rng = np.random.default_rng(2026)
                all_y, all_p = [], []
                for batch in test_loader:
                    images = batch["image"].to(device, non_blocking=True)
                    tab = batch["tabular_clean"].clone()
                    msk = batch["mask_clean"].clone()
                    labels = batch["labels"].numpy()

                    if r == "1_Drop_50pct_Observed":
                        keep = torch.from_numpy((rng.random(msk.shape) > 0.50).astype(np.float32))
                        msk = msk * keep
                        tab = tab * msk
                    elif r == "2_Demographics_Only_AgeSex":
                        msk[:, 2:] = 0.0
                        tab = tab * msk
                    elif r == "3_100pct_Missing_ImageOnly":
                        msk.zero_()
                        tab.zero_()

                    tab = tab.to(device, non_blocking=True)
                    msk = msk.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = model(images, tab, msk)
                    probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
                    all_y.append(labels)
                    all_p.append(probs)

                yt = np.concatenate(all_y, axis=0)
                yp = np.concatenate(all_p, axis=0)
                yd = np.argmax(yp, axis=1)
                m = compute_detailed_metrics(yt, yp, yd)
                regime_scores[r]["f1"].append(m["macro_f1"])
                regime_scores[r]["auroc"].append(m["auroc"])
                regime_scores[r]["auprc"].append(m["auprc"])
                regime_scores[r]["brier"].append(m["brier"])
                regime_scores[r]["pdr_f1"].append(float(m["f1_cls"][2]))

        base_f1 = float(np.mean(regime_scores["0_Observed_RealWorld"]["f1"]))
        for r in regimes:
            sc = regime_scores[r]
            rows.append({
                "model": model_type,
                "regime": r,
                "n_seeds": len(ckpts),
                "macro_f1_mean": float(np.mean(sc["f1"])),
                "macro_f1_std": float(np.std(sc["f1"], ddof=1)) if len(sc["f1"]) > 1 else 0.0,
                "delta_f1_vs_observed": float(np.mean(sc["f1"]) - base_f1),
                "auroc_mean": float(np.mean(sc["auroc"])),
                "auroc_std": float(np.std(sc["auroc"], ddof=1)) if len(sc["auroc"]) > 1 else 0.0,
                "auprc_mean": float(np.mean(sc["auprc"])),
                "pdr_f1_mean": float(np.mean(sc["pdr_f1"])),
                "brier_mean": float(np.mean(sc["brier"])),
            })
    return pd.DataFrame(rows)


# =============================================================================
# PUBLICATION-GRADE PLOTTING SUITE (UNIFIED PALETTE + ZERO OVERLAP)
# =============================================================================
def plot_label_efficiency(agg_df: pd.DataFrame, out_dir: str, ms_dir: str = None):
    """Fig. 3: Label Efficiency across 1%-100% with evenly spaced ticks (zero 75%/100% overlap)."""
    std = agg_df[agg_df["eval_mode"] == "Standard_Argmax"]
    models = [m for m in ["ssl_v5", "sup_mm", "weighted_rn50"] if m in std["model"].unique()]
    if not models:
        return

    pcts = sorted(std["label_percent"].unique())
    x_pos = np.arange(len(pcts))
    x_labels = [f"{int(v)}%" if float(v).is_integer() else f"{v}%" for v in pcts]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    panels = [
        ("macro_f1", "A. Macro-F1", "Macro-F1"),
        ("auroc", "B. Macro-AUROC", "Macro-AUROC"),
        ("auprc", "C. Macro-AUPRC", "Macro-AUPRC"),
    ]
    markers = {"ssl_v5": "o", "sup_mm": "s", "weighted_rn50": "^"}

    for ax, (metric, title, ylabel) in zip(axes, panels):
        rn_100 = std[(std["model"] == "weighted_rn50") & (std["label_percent"] == 100.0)][f"{metric}_mean"].values
        if len(rn_100) > 0:
            ax.axhline(rn_100[0], color=MODEL_COLORS["weighted_rn50"], ls=":", lw=1.25, alpha=0.65, zorder=1)
        for m in models:
            sub = std[std["model"] == m].set_index("label_percent").loc[pcts]
            y = sub[f"{metric}_mean"].to_numpy()
            sd = sub[f"{metric}_std"].to_numpy()
            z = 4 if m == "ssl_v5" else 3
            lw = 2.4 if m == "ssl_v5" else 1.9
            ax.plot(
                x_pos, y, marker=markers.get(m, "o"), lw=lw, ms=6.2,
                color=MODEL_COLORS[m], label=MODEL_LABELS[m], zorder=z,
                markeredgecolor="white", markeredgewidth=0.65,
            )
            ax.fill_between(x_pos, y - sd, y + sd, color=MODEL_COLORS[m], alpha=0.14, zorder=z - 1)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Labeled Training Data (%)", fontsize=10.5, fontweight="bold", labelpad=6)
        ax.set_ylabel(ylabel, fontsize=10.5, fontweight="bold")
        ax.set_title(title, fontsize=12.0, fontweight="bold", pad=10)
        ax.tick_params(axis="y", labelsize=9.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=len(models), fontsize=10.2, prop={"weight": "bold"})
    plt.tight_layout()
    save_pub_figure(fig, out_dir, "fig_label_efficiency", ms_dir, "Fig3_Label_Efficiency")
    plt.close(fig)


def plot_performance_and_calibration_2x2(preds: dict, out_dir: str, ms_dir: str = None):
    """Fig. 4: Unified 2x2 figure (A: ROC, B: PR, C: Confusion Matrix, D: Reliability Diagram) at 100% labels."""
    if "ssl_v5" not in preds or 100.0 not in preds["ssl_v5"]:
        return
    seeds = sorted(preds["ssl_v5"][100.0].keys())
    yt = preds["ssl_v5"][100.0][seeds[0]]["y_true"]
    y_oh = label_binarize(yt, classes=[0, 1, 2])
    yp = np.mean([preds["ssl_v5"][100.0][s]["y_prob"] for s in seeds], axis=0)
    yd = np.argmax(yp, axis=1)

    cm = confusion_matrix(yt, yd, labels=[0, 1, 2])
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    # Reliability (10 display bins, exact 15-bin ECE & multi-class Brier reported)
    conf = np.max(yp, axis=1)
    acc = (yd == yt).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 11)
    bin_conf, bin_acc = [], []
    for i in range(10):
        mask = (conf >= bins[i]) & (conf <= bins[i + 1]) if i == 0 else (conf > bins[i]) & (conf <= bins[i + 1])
        if mask.sum() > 0:
            bin_conf.append(conf[mask].mean())
            bin_acc.append(acc[mask].mean())
    ece_val = compute_ece(yt, yp, n_bins=15)
    brier_val = float(np.mean(np.sum((yp - y_oh) ** 2, axis=1)))

    # --- 1) Combined 2x2 Manuscript Figure 4 ---
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 10.2))
    ax_roc, ax_pr = axes[0, 0], axes[0, 1]
    ax_cm, ax_cal = axes[1, 0], axes[1, 1]

    # Panel A & B: ROC and PR
    for c, cname in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_oh[:, c], yp[:, c])
        auc_c = roc_auc_score(y_oh[:, c], yp[:, c])
        ax_roc.plot(fpr, tpr, lw=2.3, color=CLASS_COLORS[c], label=f"{cname} (AUROC = {auc_c:.4f})")

        prec, rec, _ = precision_recall_curve(y_oh[:, c], yp[:, c])
        ap_c = average_precision_score(y_oh[:, c], yp[:, c])
        ax_pr.plot(rec, prec, lw=2.3, color=CLASS_COLORS[c], label=f"{cname} (AUPRC = {ap_c:.4f})")

    ax_roc.plot([0, 1], [0, 1], "--", color="#64748B", lw=1.0, alpha=0.65)
    ax_roc.set_xlabel("False Positive Rate", fontsize=10.5, fontweight="bold")
    ax_roc.set_ylabel("True Positive Rate", fontsize=10.5, fontweight="bold")
    ax_roc.set_title("A. One-vs-Rest ROC Curves (100% Labels)", fontsize=11.8, fontweight="bold", pad=10)
    ax_roc.legend(loc="lower right", fontsize=9.5)

    ax_pr.set_xlabel("Recall", fontsize=10.5, fontweight="bold")
    ax_pr.set_ylabel("Precision", fontsize=10.5, fontweight="bold")
    ax_pr.set_title("B. One-vs-Rest Precision-Recall Curves (100% Labels)", fontsize=11.8, fontweight="bold", pad=10)
    ax_pr.legend(loc="lower left", fontsize=9.5)

    # Panel C: Confusion Matrix
    im = ax_cm.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax_cm.set_xticks(range(3))
    ax_cm.set_yticks(range(3))
    ax_cm.set_xticklabels(CLASS_NAMES, fontsize=10.0, fontweight="bold")
    ax_cm.set_yticklabels(CLASS_NAMES, fontsize=10.0, fontweight="bold")
    ax_cm.set_xlabel("Predicted Label", fontsize=10.5, fontweight="bold")
    ax_cm.set_ylabel("True Label", fontsize=10.5, fontweight="bold")
    ax_cm.set_title("C. Confusion Matrix (Row-Normalized, 100%)", fontsize=11.8, fontweight="bold", pad=10)
    ax_cm.grid(False)
    for i in range(3):
        for j in range(3):
            txt_c = "white" if cm_norm[i, j] > 0.55 else "#0F172A"
            ax_cm.text(j, i, f"{cm_norm[i, j]*100:.1f}%\n({cm[i, j]})", ha="center", va="center", color=txt_c, fontsize=10.2, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9.0)

    # Panel D: Reliability Diagram
    ax_cal.plot([0, 1], [0, 1], "--", color="#64748B", lw=1.1, alpha=0.75, label="Perfect Calibration")
    ax_cal.plot(
        bin_conf, bin_acc, "o-", lw=2.3, ms=6.8, color=MODEL_COLORS["ssl_v5"],
        markeredgecolor="white", markeredgewidth=0.7,
        label=f"Multimodal SSL Ensemble\n(15-bin ECE = {ece_val:.4f}, Brier = {brier_val:.4f})",
    )
    ax_cal.set_xlabel("Mean Predicted Confidence", fontsize=10.5, fontweight="bold")
    ax_cal.set_ylabel("Empirical Accuracy", fontsize=10.5, fontweight="bold")
    ax_cal.set_title("D. Reliability Diagram (100% Labels)", fontsize=11.8, fontweight="bold", pad=10)
    ax_cal.set_xlim(0.0, 1.02)
    ax_cal.set_ylim(0.0, 1.02)
    ax_cal.legend(loc="lower right", fontsize=9.3)

    plt.tight_layout(pad=2.0)
    save_pub_figure(fig, out_dir, "fig_performance_calibration_100", ms_dir, "Fig4_Performance_Calibration_100")
    plt.close(fig)

    # --- 2) Also update legacy 2-panel files in evaluation_v5/ with unified palette ---
    fig_rp, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5))
    for c, cname in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_oh[:, c], yp[:, c])
        ax1.plot(fpr, tpr, lw=2.2, color=CLASS_COLORS[c], label=f"{cname} (AUROC = {roc_auc_score(y_oh[:, c], yp[:, c]):.4f})")
        prec, rec, _ = precision_recall_curve(y_oh[:, c], yp[:, c])
        ax2.plot(rec, prec, lw=2.2, color=CLASS_COLORS[c], label=f"{cname} (AUPRC = {average_precision_score(y_oh[:, c], yp[:, c]):.4f})")
    ax1.plot([0, 1], [0, 1], "--", color="#64748B", lw=1.0, alpha=0.6)
    ax1.set_xlabel("False Positive Rate", fontweight="bold")
    ax1.set_ylabel("True Positive Rate", fontweight="bold")
    ax1.set_title("One-vs-Rest ROC Curves (100% Labels)", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=9.2)
    ax2.set_xlabel("Recall", fontweight="bold")
    ax2.set_ylabel("Precision", fontweight="bold")
    ax2.set_title("One-vs-Rest Precision-Recall Curves (100% Labels)", fontweight="bold")
    ax2.legend(loc="lower left", fontsize=9.2)
    plt.tight_layout()
    save_pub_figure(fig_rp, out_dir, "fig_roc_pr_100")
    plt.close(fig_rp)

    fig_cc, (ax3, ax4) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    im2 = ax3.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax3.set_xticks(range(3)); ax3.set_yticks(range(3))
    ax3.set_xticklabels(CLASS_NAMES, fontweight="bold"); ax3.set_yticklabels(CLASS_NAMES, fontweight="bold")
    ax3.set_xlabel("Predicted Label", fontweight="bold"); ax3.set_ylabel("True Label", fontweight="bold")
    ax3.set_title("Confusion Matrix (Row-Normalized, 100%)", fontweight="bold")
    ax3.grid(False)
    for i in range(3):
        for j in range(3):
            ax3.text(j, i, f"{cm_norm[i, j]*100:.1f}%\n({cm[i, j]})", ha="center", va="center",
                     color=("white" if cm_norm[i, j] > 0.55 else "#0F172A"), fontsize=9.8, fontweight="bold")
    fig_cc.colorbar(im2, ax=ax3, fraction=0.046, pad=0.04)
    ax4.plot([0, 1], [0, 1], "--", color="#64748B", lw=1.0, alpha=0.7, label="Perfect Calibration")
    ax4.plot(bin_conf, bin_acc, "o-", lw=2.2, color=MODEL_COLORS["ssl_v5"], label=f"SSL V5 (ECE={ece_val:.4f}, Brier={brier_val:.4f})")
    ax4.set_xlabel("Mean Predicted Confidence", fontweight="bold"); ax4.set_ylabel("Empirical Accuracy", fontweight="bold")
    ax4.set_title("Reliability Diagram (100% Labels)", fontweight="bold")
    ax4.set_xlim(0.0, 1.02); ax4.set_ylim(0.0, 1.02); ax4.legend(loc="lower right", fontsize=9.0)
    plt.tight_layout()
    save_pub_figure(fig_cc, out_dir, "fig_confusion_calibration_100")
    plt.close(fig_cc)


def plot_missing_modality(mm_df: pd.DataFrame, out_dir: str, ms_dir: str = None):
    """Fig. 5: Missing-Modality Stress Test with clean x-dodge to eliminate error-bar collision."""
    if mm_df.empty:
        return
    regime_labels = {
        "0_Observed_RealWorld": "Observed\n(Real-World)",
        "1_Drop_50pct_Observed": "50% Clinical\nDropped",
        "2_Demographics_Only_AgeSex": "Demographics\nOnly (Age, Sex)",
        "3_100pct_Missing_ImageOnly": "100% Missing\n(Image-Only)",
    }
    regimes = [r for r in regime_labels if r in mm_df["regime"].unique()]
    models = [m for m in ["ssl_v5", "sup_mm", "ssl_concat"] if m in mm_df["model"].unique()]
    if not models:
        return

    dodges = {"ssl_v5": -0.09, "sup_mm": 0.0, "ssl_concat": +0.09}
    markers = {"ssl_v5": "o", "sup_mm": "s", "ssl_concat": "D"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))
    x = np.arange(len(regimes))
    for m in models:
        sub = mm_df[mm_df["model"] == m].set_index("regime").loc[regimes]
        xd = x + dodges.get(m, 0.0)
        lw = 2.4 if m == "ssl_v5" else 1.9
        z = 4 if m == "ssl_v5" else 3
        ax1.errorbar(
            xd, sub["macro_f1_mean"], yerr=sub["macro_f1_std"], marker=markers.get(m, "o"),
            ms=6.2, lw=lw, capsize=4, capthick=1.3, elinewidth=1.4,
            color=MODEL_COLORS[m], label=MODEL_LABELS[m], zorder=z,
            markeredgecolor="white", markeredgewidth=0.65,
        )
        ax2.errorbar(
            xd, sub["auroc_mean"], yerr=sub["auroc_std"], marker=markers.get(m, "s"),
            ms=6.2, lw=lw, capsize=4, capthick=1.3, elinewidth=1.4,
            color=MODEL_COLORS[m], label=MODEL_LABELS[m], zorder=z,
            markeredgecolor="white", markeredgewidth=0.65,
        )

    for ax, title, ylabel in [
        (ax1, "A. Macro-F1 under Clinical Missingness", "Macro-F1"),
        (ax2, "B. Macro-AUROC under Clinical Missingness", "Macro-AUROC"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels([regime_labels[r] for r in regimes], fontsize=9.2, fontweight="bold")
        ax.set_xlim(-0.42, len(regimes) - 0.58)
        ax.set_ylabel(ylabel, fontsize=10.5, fontweight="bold")
        ax.set_title(title, fontsize=11.8, fontweight="bold", pad=10)
        ax.tick_params(axis="y", labelsize=9.5)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=len(models), fontsize=10.2, prop={"weight": "bold"})
    plt.tight_layout()
    save_pub_figure(fig, out_dir, "fig_missing_modality", ms_dir, "Fig5_Missing_Modality_Stress")
    plt.close(fig)


def plot_ssl_convergence(ssl_history_csv: str, out_dir: str, ms_dir: str = None):
    """Supp. Fig. S1: Stage 1 Hybrid SSL Loss Convergence & Validation Effective Rank Audit."""
    if not os.path.exists(ssl_history_csv):
        return
    ssl_df = pd.read_csv(ssl_history_csv)
    if ssl_df.empty:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    ep = ssl_df["epoch"].to_numpy()
    best_row = ssl_df.loc[ssl_df["val_loss"].idxmin()]
    best_ep = int(best_row["epoch"])

    ax1.plot(ep, ssl_df["train_loss"], lw=2.2, color="#1F4E79", label="Train Total Loss")
    ax1.plot(ep, ssl_df["val_loss"], lw=2.4, color="#D96B27", label="Val Total Loss")
    ax1.plot(ep, ssl_df["val_moco"], lw=1.6, ls="--", color="#4C8DA2", label="Val MoCo Loss")
    ax1.axvspan(1, 3, color="#E2E8F0", alpha=0.55, label="Backbone Freeze (Ep. 1–3)")
    ax1.axvline(best_ep, color="#8B2F35", ls=":", lw=1.6)
    ax1.scatter([best_ep], [best_row["val_loss"]], color="#8B2F35", s=55, zorder=6)
    ax1.annotate(
        f"Best Ep. {best_ep}\n(Val = {best_row['val_loss']:.4f})",
        xy=(best_ep, best_row["val_loss"]), xytext=(best_ep + 3.0, best_row["val_loss"] + 0.35),
        fontsize=8.8, fontweight="bold", color="#8B2F35",
        arrowprops=dict(arrowstyle="->", color="#8B2F35", lw=1.1),
    )
    ax1.set_xlabel("Pre-Training Epoch", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Hybrid SSL Loss", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. Stage 1 SSL Convergence (MoCo-v2 + VICReg)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=8.8)

    ax2.plot(ep, ssl_df["val_img_erank"], "o-", ms=4.0, lw=2.2, color="#1F4E79", label="Visual Embedding eRank (d = 256)")
    ax2.plot(ep, ssl_df["val_tab_erank"], "s-", ms=4.0, lw=2.2, color="#2E7D6B", label="Tabular Embedding eRank (d = 256)")
    ax2.axvspan(1, 3, color="#E2E8F0", alpha=0.55)
    ax2.axvline(best_ep, color="#8B2F35", ls=":", lw=1.6)
    ax2.scatter([best_ep, best_ep], [best_row["val_img_erank"], best_row["val_tab_erank"]], color="#8B2F35", s=50, zorder=6)
    ax2.annotate(
        f"Vis eRank = {best_row['val_img_erank']:.1f}",
        xy=(best_ep, best_row["val_img_erank"]), xytext=(best_ep + 2.5, best_row["val_img_erank"] - 22),
        fontsize=8.8, fontweight="bold", color="#1F4E79",
        arrowprops=dict(arrowstyle="->", color="#1F4E79", lw=1.1),
    )
    ax2.annotate(
        f"Tab eRank = {best_row['val_tab_erank']:.1f}",
        xy=(best_ep, best_row["val_tab_erank"]), xytext=(best_ep + 2.5, best_row["val_tab_erank"] + 18),
        fontsize=8.8, fontweight="bold", color="#2E7D6B",
        arrowprops=dict(arrowstyle="->", color="#2E7D6B", lw=1.1),
    )
    ax2.set_xlabel("Pre-Training Epoch", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Validation Effective Rank (eRank)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. Dimensional Collapse Audit (Validation eRank)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(loc="center right", fontsize=8.8)

    plt.tight_layout()
    save_pub_figure(fig, out_dir, "supp_fig_ssl_convergence", ms_dir, "Supp_Fig_S1_SSL_Convergence")
    plt.close(fig)


def write_markdown_summary(out_dir: str, agg_df: pd.DataFrame, pair_df: pd.DataFrame, boot_df: pd.DataFrame, sg_df: pd.DataFrame, gate_df: pd.DataFrame, mm_df: pd.DataFrame):
    lines = ["# BRSET Multimodal SSL V5 — Publication Evaluation Summary\n"]

    if not agg_df.empty:
        lines.append("## 1. Main Performance Summary (Standard Argmax, Mean ± SD across Seeds)\n")
        std = agg_df[agg_df["eval_mode"] == "Standard_Argmax"].sort_values(["label_percent", "model"], ascending=[False, True])
        lines.append("| Labels | Model | Seeds | Macro-F1 | Macro-AUROC | Macro-AUPRC | Brier | ECE | NPDR F1 | PDR F1 | Ref-DR Sens/Spec | PDR→Normal |")
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for _, r in std.iterrows():
            pct_s = f"{int(r['label_percent'])}%" if float(r["label_percent"]).is_integer() else f"{r['label_percent']}%"
            lines.append(
                f"| {pct_s} | `{r['model']}` | {int(r['n_seeds'])} | "
                f"{r['macro_f1_mean']:.4f}±{r['macro_f1_std']:.4f} | "
                f"{r['auroc_mean']:.4f}±{r['auroc_std']:.4f} | "
                f"{r['auprc_mean']:.4f}±{r['auprc_std']:.4f} | "
                f"{r['brier_mean']:.4f}±{r['brier_std']:.4f} | "
                f"{r['ece_mean']:.4f} | "
                f"{r['f1_npdr_mean']:.4f} | {r['f1_pdr_mean']:.4f} | "
                f"{r['ref_sens_mean']:.3f}/{r['ref_spec_mean']:.3f} | "
                f"{r['pdr_missed_as_normal_mean']:.1f}/40 |"
            )
        lines.append("")

    if not boot_df.empty:
        lines.append("## 2. Patient-Level Cluster Bootstrap & Exact McNemar Tests (Seed-Ensemble)\n")
        lines.append("| Labels | Comparison | Δ Macro-F1 (95% CI, p) | Δ AUROC (95% CI, p) | Δ AUPRC (95% CI, p) | McNemar (b/c, p) |")
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: |")
        for _, r in boot_df[boot_df["comparison"] != "ssl_v5_ensemble"].sort_values(["label_percent", "comparison"], ascending=[False, True]).iterrows():
            pct_s = f"{int(r['label_percent'])}%"
            lines.append(
                f"| {pct_s} | `{r['comparison']}` | "
                f"{r['delta_macro_f1_mean']:+.4f} ([{r['delta_macro_f1_ci_low']:+.4f}, {r['delta_macro_f1_ci_high']:+.4f}], p={r['delta_macro_f1_p']:.4f}) | "
                f"{r['delta_auroc_mean']:+.4f} ([{r['delta_auroc_ci_low']:+.4f}, {r['delta_auroc_ci_high']:+.4f}], p={r['delta_auroc_p']:.4f}) | "
                f"{r['delta_auprc_mean']:+.4f} ([{r['delta_auprc_ci_low']:+.4f}, {r['delta_auprc_ci_high']:+.4f}], p={r['delta_auprc_p']:.4f}) | "
                f"{int(r['mcnemar_b'])}/{int(r['mcnemar_c'])} (p={r['mcnemar_p']:.4f}) |"
            )
        lines.append("")

    if not gate_df.empty:
        lines.append("## 3. Learned Gate & Visual-vs-Multimodal Residual Contribution\n")
        lines.append("| Model | Labels | Gate tanh(α) [N, NP, P] | Visual-Only F1 | Full MM F1 | ΔF1 (MM−Vis) | Rescued / Harmed |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for _, r in gate_df.sort_values(["model", "label_percent"], ascending=[True, False]).iterrows():
            lines.append(
                f"| `{r['model']}` | {int(r['label_percent'])}% | "
                f"[{r['gate_normal_mean']:+.3f}, {r['gate_npdr_mean']:+.3f}, {r['gate_pdr_mean']:+.3f}] | "
                f"{r['vis_only_f1_mean']:.4f} | {r['full_mm_f1_mean']:.4f} | "
                f"{r['delta_f1_mm_minus_vis']:+.4f} | {r['mean_cases_rescued_by_mm']:.1f} / {r['mean_cases_harmed_by_mm']:.1f} |"
            )
        lines.append("")

    if not mm_df.empty:
        lines.append("## 4. Missing-Modality Stress Test (100% Labels)\n")
        lines.append("| Model | Regime | Macro-F1 | ΔF1 vs Observed | Macro-AUROC | Macro-AUPRC | PDR F1 | Brier |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for _, r in mm_df.iterrows():
            lines.append(
                f"| `{r['model']}` | `{r['regime']}` | {r['macro_f1_mean']:.4f}±{r['macro_f1_std']:.4f} | "
                f"{r['delta_f1_vs_observed']:+.4f} | {r['auroc_mean']:.4f} | {r['auprc_mean']:.4f} | "
                f"{r['pdr_f1_mean']:.4f} | {r['brier_mean']:.4f} |"
            )
        lines.append("")

    if not sg_df.empty:
        lines.append("## 5. Clinical & Camera Subgroup Performance (100% Labels)\n")
        sub100 = sg_df[sg_df["label_percent"] == 100.0]
        if not sub100.empty:
            lines.append("| Subgroup | n (NPDR/PDR) | Model | Macro-F1 | AUROC | AUPRC | Brier |")
            lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: |")
            for _, r in sub100.iterrows():
                lines.append(
                    f"| `{r['subgroup']}` | {int(r['n_images'])} ({int(r['n_npdr'])}/{int(r['n_pdr'])}) | `{r['model']}` | "
                    f"{r['macro_f1_mean']:.4f}±{r['macro_f1_std']:.4f} | {r['auroc_mean']:.4f} | {r['auprc_mean']:.4f} | {r['brier_mean']:.4f} |"
                )
            lines.append("")

    md_path = os.path.join(out_dir, "paper_v5_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"📝 Saved manuscript summary: {md_path}")


def main():
    parser = argparse.ArgumentParser(description="Publication-Grade V5 Statistical Evaluation Suite")
    parser.add_argument("--n_boot", type=int, default=2000, help="Patient-level cluster bootstrap resamples")
    parser.add_argument("--skip_missing_modality", action="store_true", help="Skip GPU inference stress test")
    parser.add_argument("--plots_only", action="store_true", help="Fast mode: regenerate all harmonized figures from existing CSVs & NPZs")
    args = parser.parse_args()

    with open(os.path.join(CURRENT_DIR, "config_v5.yaml"), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    exp_root = resolve_project_path(config["finetuning"]["save_dir"])
    base_v5_dir = os.path.dirname(exp_root)
    out_dir = os.path.join(base_v5_dir, "evaluation_v5")
    ms_dir = os.path.join(base_v5_dir, "manuscript_figures")
    ssl_hist_csv = os.path.join(resolve_project_path(config["ssl_training"]["checkpoint_dir"]), "ssl_v5_history.csv")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ms_dir, exist_ok=True)

    print(f"🔎 Scanning completed V5 runs in: {exp_root}")
    preds = discover_predictions(exp_root)
    if not preds:
        print("❌ No completed V5 predictions found yet.")
        return

    if args.plots_only:
        print("⚡ Running in --plots_only mode (loading saved CSVs & predictions)...")
        agg_df = pd.read_csv(os.path.join(out_dir, "table_main_metrics.csv"))
        mm_csv = os.path.join(out_dir, "table_missing_modality.csv")
        mm_df = pd.read_csv(mm_csv) if os.path.exists(mm_csv) else pd.DataFrame()
        plot_label_efficiency(agg_df, out_dir, ms_dir)
        plot_performance_and_calibration_2x2(preds, out_dir, ms_dir)
        plot_missing_modality(mm_df, out_dir, ms_dir)
        plot_ssl_convergence(ssl_hist_csv, out_dir, ms_dir)
        print(f"✅ Regenerated harmonized evaluation figures in:\n   • {out_dir}\n   • {ms_dir}")
        return

    csv_path = resolve_project_path(config["dataset"]["csv_path"])
    full_df = verify_and_load_master_split_v5(csv_path)
    scaler_tab = fit_train_only_scaler_v5(full_df)
    test_df = full_df[full_df["split"] == "test"].reset_index(drop=True)

    for m, pdict in preds.items():
        summary_counts = ", ".join(f"{int(p)}%:{len(s)}s" for p, s in sorted(pdict.items()))
        print(f"  • {m:<15} -> {summary_counts}")

    per_seed_df, agg_df = compute_main_tables(preds)
    per_seed_df.to_csv(os.path.join(out_dir, "table_per_seed_raw.csv"), index=False)
    agg_df.to_csv(os.path.join(out_dir, "table_main_metrics.csv"), index=False)

    pair_df = compute_pairwise_seed_stats(per_seed_df, preds)
    pair_df.to_csv(os.path.join(out_dir, "table_pairwise_stats.csv"), index=False)

    print(f"📊 Running patient-level cluster bootstrap (n_boot={args.n_boot})...")
    boot_df = compute_bootstrap_and_mcnemar(preds, n_boot=args.n_boot)
    boot_df.to_csv(os.path.join(out_dir, "table_patient_bootstrap.csv"), index=False)

    sg_df = compute_subgroup_analysis(preds, test_df)
    sg_df.to_csv(os.path.join(out_dir, "table_subgroups.csv"), index=False)

    gate_df = compute_gate_residual_analysis(preds)
    gate_df.to_csv(os.path.join(out_dir, "table_gate_residual.csv"), index=False)

    if args.skip_missing_modality:
        mm_df = pd.DataFrame()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mm_df = run_missing_modality_stress_test(config, full_df, scaler_tab, exp_root, device)
        mm_df.to_csv(os.path.join(out_dir, "table_missing_modality.csv"), index=False)

    plot_label_efficiency(agg_df, out_dir, ms_dir)
    plot_performance_and_calibration_2x2(preds, out_dir, ms_dir)
    plot_missing_modality(mm_df, out_dir, ms_dir)
    plot_ssl_convergence(ssl_hist_csv, out_dir, ms_dir)
    write_markdown_summary(out_dir, agg_df, pair_df, boot_df, sg_df, gate_df, mm_df)

    print(f"✅ All V5 evaluation tables & harmonized figures saved to:\n   • {out_dir}\n   • {ms_dir}")


if __name__ == "__main__":
    main()
