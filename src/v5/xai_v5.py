import os
import sys
import argparse
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.path import Path
from matplotlib.patches import PathPatch, FancyBboxPatch, Patch

import yaml
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats as sp_stats
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
sys.path.insert(0, CURRENT_DIR)

from dataset_v5 import (
    verify_and_load_master_split_v5,
    fit_train_only_scaler_v5,
    parse_clinical_dataframe_v5,
    detect_image_column,
    TABULAR_COLS_V5,
)
from models_v5 import BRSETClassifierV5
from train_experiment_v5 import (
    build_or_open_image_cache,
    FastMmapBRSETDatasetV5,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


# =============================================================================
# UNIFIED MANUSCRIPT PALETTE & STYLE (MATCHED TO FIG. 1 – FIG. 5)
# =============================================================================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.95,
    "axes.titlecolor": "#0F172A",
    "axes.labelcolor": "#0F172A",
    "xtick.color": "#1E293B",
    "ytick.color": "#0F172A",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.alpha": 0.50,
    "svg.fonttype": "path",
    "savefig.bbox": "tight",
})

CLASS_NAMES = ["Normal", "NPDR", "PDR"]
CLASS_COLORS = ["#264653", "#D97724", "#8B2F35"]        # Deep Slate-Teal, Rich Amber, Deep Crimson
CLASS_TEXT_COLORS = ["#1D3842", "#9A4E0F", "#7A2026"]   # High-contrast label colors on white
POS_COLOR = "#2E7D6B"                                   # Deep Forest-Teal (+SHAP)
NEG_COLOR = "#C87D4B"                                   # Warm Terracotta-Amber (-SHAP)
NODE_LEFT_COLOR = "#1F3B52"                             # Deep Steel-Navy (Fig. 1 & 2 banner)

FEATURE_DISPLAY_NAMES = {
    "patient_age": "Age (years)",
    "patient_sex": "Sex (Male)",
    "diabetes": "Diabetes History",
    "diabetes_time_y": "Diabetes Duration (y)",
    "insuline": "Insulin Use",
    "hypertension": "Hypertension",
    "diabetes_type1": "Type 1 Diabetes",
}

TRAPZ_FN = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def resolve_project_path(rel_path: str) -> str:
    return rel_path if os.path.isabs(rel_path) else os.path.join(PROJECT_ROOT, rel_path)


def save_pub_figure(fig, orig_base: str, ms_dir: str = None, ms_stem: str = None, dpi: int = 500):
    """Save to original path (PNG/PDF) and unified manuscript_figures dir (PNG 500dpi + SVG + PDF)."""
    os.makedirs(os.path.dirname(orig_base), exist_ok=True)
    fig.savefig(f"{orig_base}.png", dpi=dpi, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(f"{orig_base}.pdf", bbox_inches="tight", facecolor="#FFFFFF")
    if ms_dir and ms_stem:
        os.makedirs(ms_dir, exist_ok=True)
        fig.savefig(os.path.join(ms_dir, f"{ms_stem}.png"), dpi=dpi, bbox_inches="tight", facecolor="#FFFFFF")
        fig.savefig(os.path.join(ms_dir, f"{ms_stem}.svg"), format="svg", bbox_inches="tight", facecolor="#FFFFFF")
        fig.savefig(os.path.join(ms_dir, f"{ms_stem}.pdf"), bbox_inches="tight", facecolor="#FFFFFF")


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=10.0)


def format_feature_value(col_name: str, raw_val: float, is_present: float) -> str:
    if is_present < 0.5 or np.isnan(raw_val):
        return "N/A"
    if col_name == "patient_age":
        return f"{raw_val:.0f}y"
    if col_name == "diabetes_time_y":
        return f"{raw_val:.1f}y"
    if col_name == "patient_sex":
        return "Male" if raw_val >= 0.5 else "Female"
    return "Yes" if raw_val >= 0.5 else "No"


def arr_to_norm_tensor(arr_uint8: np.ndarray, device) -> torch.Tensor:
    t = (torch.from_numpy(np.array(arr_uint8, copy=True)).permute(2, 0, 1).float().div_(255.0) - IMAGENET_MEAN) / IMAGENET_STD
    return t.unsqueeze(0).to(device)


def gaussian_blur_tensor(img_t: torch.Tensor, kernel_size: int = 31, sigma: float = 10.0) -> torch.Tensor:
    coords = torch.arange(kernel_size, dtype=img_t.dtype, device=img_t.device) - (kernel_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    k2d = (g[:, None] * g[None, :]).view(1, 1, kernel_size, kernel_size).repeat(3, 1, 1, 1)
    pad = kernel_size // 2
    return F.conv2d(F.pad(img_t, (pad, pad, pad, pad), mode="reflect"), k2d, groups=3)


def overlay_cam_on_image(img_rgb_float, cam_2d, alpha=0.45, cmap_name="jet", gamma=1.15):
    """High-contrast Nature-style retinal overlay with crisp pure-black outer FOV border."""
    H, W = img_rgb_float.shape[:2]
    cam_t = torch.tensor(cam_2d, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    cam_r = F.interpolate(cam_t, size=(H, W), mode="bicubic", align_corners=False)[0, 0].numpy()
    cam_r = np.clip(cam_r, 0.0, None)

    cmin, cmax = cam_r.min(), cam_r.max()
    cam_n = (cam_r - cmin) / (cmax - cmin) if (cmax - cmin > 1e-8) else np.zeros_like(cam_r)
    cam_n = np.power(cam_n, gamma)

    retinal_mask = (img_rgb_float.mean(axis=2) > 0.05).astype(np.float32)
    heatmap = plt.get_cmap(cmap_name)(cam_n)[:, :, :3]
    blended = (1.0 - alpha) * img_rgb_float + alpha * heatmap
    blended = np.where(retinal_mask[:, :, None] > 0, blended, img_rgb_float)
    return np.clip(blended, 0.0, 1.0), cam_n * retinal_mask


# =============================================================================
# 1. VISUAL XAI: Grad-CAM++ & Multi-Scale LayerCAM (layer3 14x14 + layer4 7x7)
# =============================================================================
class MultimodalVisualCAMV5:
    def __init__(self, model: BRSETClassifierV5, device):
        self.model = model
        self.device = device
        self.a4 = self.g4 = self.a3 = self.g3 = None
        self._h4 = model.ssl_base.vision_encoder.backbone[7].register_forward_hook(self._hook4)
        self._h3 = model.ssl_base.vision_encoder.backbone[6].register_forward_hook(self._hook3)

    def _hook4(self, module, inputs, output):
        self.a4 = output
        if output.requires_grad:
            output.register_hook(lambda g: setattr(self, "g4", g))

    def _hook3(self, module, inputs, output):
        self.a3 = output
        if output.requires_grad:
            output.register_hook(lambda g: setattr(self, "g3", g))

    def remove(self):
        self._h4.remove()
        self._h3.remove()

    @staticmethod
    def _normalize(t):
        arr = t.detach().cpu().numpy()
        lo, hi = float(arr.min()), float(arr.max())
        return (arr - lo) / (hi - lo) if (hi - lo > 1e-8) else np.zeros_like(arr)

    def compute(self, image, tabular, mask, target_class: int):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.a4 = self.g4 = self.a3 = self.g3 = None

        img_in = image.to(self.device).requires_grad_(True)
        logits = self.model(img_in, tabular.to(self.device), mask.to(self.device))
        logits[0, target_class].backward()

        A4, G4 = self.a4[0].detach().float(), self.g4[0].detach().float()
        A3, G3 = self.a3[0].detach().float(), self.g3[0].detach().float()

        # 1) Grad-CAM++ (layer4)
        G2, G3p = G4.pow(2), G4.pow(3)
        denom = 2.0 * G2 + (A4 * G3p).sum(dim=(1, 2), keepdim=True)
        denom = torch.where(denom != 0.0, denom, torch.ones_like(denom) * 1e-7)
        alpha_pp = G2 / (denom + 1e-7)
        cam_gcpp = F.relu(((alpha_pp * F.relu(G4)).sum(dim=(1, 2), keepdim=True) * A4).sum(dim=0))

        # 2) Multi-Scale LayerCAM (fusing layer3 14x14 + layer4 7x7)
        lc4 = F.relu((F.relu(G4) * A4).sum(dim=0))
        lc3 = F.relu((F.relu(G3) * A3).sum(dim=0))
        lc4_up = F.interpolate(lc4.unsqueeze(0).unsqueeze(0), size=lc3.shape, mode="bilinear", align_corners=False)[0, 0]
        lc3_n = lc3 / (lc3.max() + 1e-8)
        lc4_n = lc4_up / (lc4_up.max() + 1e-8)
        cam_ms_lc = 0.50 * lc4_n + 0.50 * (lc3_n * torch.sqrt(lc4_n + 1e-6))

        return {
            "Grad-CAM++": self._normalize(cam_gcpp),
            "Multi-Scale LayerCAM": self._normalize(cam_ms_lc),
        }


# =============================================================================
# 2. MASK-AWARE LOGIT-SPACE PERMUTATION SHAP (V5 Gated Residual Exact Match)
# =============================================================================
@torch.no_grad()
def forward_from_cached_vision_logits_v5(model: BRSETClassifierV5, img_emb_1, bb_feat_1, vis_logits_1, tabular_batch, mask_batch):
    B = tabular_batch.shape[0]
    tab_emb = model.ssl_base.tabular_encoder(tabular_batch, mask_batch)
    img_emb = img_emb_1.expand(B, -1)
    bb_feat = bb_feat_1.expand(B, -1)
    vis_logits = vis_logits_1.expand(B, -1)

    new_img, new_tab = model.meta_fusion(img_emb, tab_emb)
    enr_img, enr_tab, vis_ctx = model.cross_attn(new_img, new_tab, bb_feat)
    fused = torch.cat((enr_img, enr_tab, vis_ctx), dim=1)

    mm_logits = model.multimodal_head(fused)
    gate = torch.tanh(model.multimodal_alpha)
    has_any = (mask_batch.sum(dim=1, keepdim=True) > 0.5).to(vis_logits.dtype)
    return (vis_logits + has_any * gate * mm_logits).float()


def build_observed_marginal_background(train_z: np.ndarray, train_mask: np.ndarray, bg_samples: int = 60, seed: int = 42) -> np.ndarray:
    rng = np.random.RandomState(seed)
    n_feats = train_z.shape[1]
    bg = np.zeros((bg_samples, n_feats), dtype=np.float32)
    for j in range(n_feats):
        obs_vals = train_z[train_mask[:, j] > 0.5, j]
        if len(obs_vals) > 0:
            bg[:, j] = rng.choice(obs_vals, size=bg_samples, replace=(len(obs_vals) < bg_samples))
    return bg


def compute_mask_aware_shap_v5(model, test_cache, selected_positions, train_z, train_mask, device, bg_samples=60, nsamples=256):
    if not HAS_SHAP:
        raise ImportError("Package 'shap' is not installed. Run: pip install shap")

    background = build_observed_marginal_background(train_z, train_mask, bg_samples=bg_samples, seed=42)
    num_samples = len(selected_positions)
    num_features = background.shape[1]
    shap_values_all = np.zeros((num_samples, num_features, 3), dtype=np.float32)

    masker = shap.maskers.Independent(background, max_samples=bg_samples)

    for out_i, pos in enumerate(tqdm(selected_positions, desc="Computing Mask-Aware Logit SHAP (Permutation)")):
        img_emb_1 = test_cache["img_emb"][pos:pos + 1].to(device)
        bb_feat_1 = test_cache["backbone_feat"][pos:pos + 1].to(device)
        vis_log_1 = test_cache["vis_logits"][pos:pos + 1].to(device)
        x_patient = test_cache["tabular"][pos:pos + 1].astype(np.float32)
        m_patient_1 = torch.tensor(test_cache["mask"][pos:pos + 1], dtype=torch.float32, device=device)

        def predict_logits_fn(tab_np):
            tab_t = torch.tensor(tab_np, dtype=torch.float32, device=device)
            msk_t = m_patient_1.expand(tab_t.shape[0], -1)
            logits = forward_from_cached_vision_logits_v5(model, img_emb_1, bb_feat_1, vis_log_1, tab_t, msk_t)
            return logits.cpu().numpy()

        explainer = shap.Explainer(predict_logits_fn, masker, algorithm="permutation")
        exp = explainer(x_patient, max_evals=max(nsamples, 2 * num_features + 1), silent=True)
        shap_values_all[out_i] = exp.values[0]

    return shap_values_all


@torch.no_grad()
def run_full_test_inference_v5(model: BRSETClassifierV5, test_ds: FastMmapBRSETDatasetV5, device, batch_size=64):
    model.eval()
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    img_embs, bb_feats, vis_logits_l, mm_logits_l, full_logits_l = [], [], [], [], []
    tabulars, masks_l, labels_l = [], [], []
    gate = torch.tanh(model.multimodal_alpha).detach()

    for batch in tqdm(loader, desc="Caching V5 Test Embeddings & Logits"):
        images = batch["image"].to(device, non_blocking=True)
        tabular = batch["tabular_clean"].to(device, non_blocking=True)
        masks = batch["mask_clean"].to(device, non_blocking=True)

        img_emb, tab_emb, bb_feat = model.ssl_base.forward_with_backbone(images, tabular, masks)
        new_img, new_tab = model.meta_fusion(img_emb, tab_emb)
        enr_img, enr_tab, vis_ctx = model.cross_attn(new_img, new_tab, bb_feat)
        fused = torch.cat((enr_img, enr_tab, vis_ctx), dim=1)

        mm_logits = model.multimodal_head(fused)
        vis_logits = model.visual_residual_head(bb_feat)
        has_any = (masks.sum(dim=1, keepdim=True) > 0.5).to(vis_logits.dtype)
        full_logits = vis_logits + has_any * gate * mm_logits

        img_embs.append(img_emb.cpu())
        bb_feats.append(bb_feat.cpu())
        vis_logits_l.append(vis_logits.cpu())
        mm_logits_l.append(mm_logits.cpu())
        full_logits_l.append(full_logits.cpu())
        tabulars.append(batch["tabular_clean"].numpy())
        masks_l.append(batch["mask_clean"].numpy())
        labels_l.append(batch["labels"].numpy())

    full_logits_all = torch.cat(full_logits_l, dim=0)
    vis_logits_all = torch.cat(vis_logits_l, dim=0)
    mm_logits_all = torch.cat(mm_logits_l, dim=0)
    full_probs = torch.softmax(full_logits_all.float(), dim=1).numpy()
    vis_probs = torch.softmax(vis_logits_all.float(), dim=1).numpy()

    return {
        "img_emb": torch.cat(img_embs, dim=0),
        "backbone_feat": torch.cat(bb_feats, dim=0),
        "vis_logits": vis_logits_all,
        "mm_logits": mm_logits_all,
        "full_probs": full_probs,
        "vis_probs": vis_probs,
        "full_preds": np.argmax(full_probs, axis=1),
        "vis_preds": np.argmax(vis_probs, axis=1),
        "tabular": np.concatenate(tabulars, axis=0),
        "mask": np.concatenate(masks_l, axis=0),
        "labels": np.concatenate(labels_l, axis=0),
        "gate": gate.cpu().numpy()[0],
    }


def auto_select_4_cases(test_cache, raw_tab, mask_tab, patient_ids):
    labels = test_cache["labels"]
    preds = test_cache["full_preds"]
    probs = test_cache["full_probs"]
    vis_preds = test_cache["vis_preds"]
    vis_probs = test_cache["vis_probs"]
    comp = mask_tab.sum(axis=1)

    used_pats = set()

    def pick_best(cond, score):
        cand = np.where(cond)[0]
        if len(cand) == 0:
            return None
        order = np.argsort(-score[cand])
        for idx_o in order:
            p = int(cand[idx_o])
            if patient_ids[p] not in used_pats:
                used_pats.add(patient_ids[p])
                return p
        return int(cand[order[0]])

    p_norm = pick_best((labels == 0) & (preds == 0) & (comp >= 5), probs[:, 0] + 0.05 * (raw_tab[:, 2] == 1.0))
    if p_norm is None:
        p_norm = pick_best((labels == 0) & (preds == 0), probs[:, 0])

    p_npdr = pick_best((labels == 1) & (preds == 1) & (comp >= 6), probs[:, 1])
    if p_npdr is None:
        p_npdr = pick_best((labels == 1) & (preds == 1), probs[:, 1] + 0.05 * comp)

    p_pdr = pick_best((labels == 2) & (preds == 2) & (comp >= 6), probs[:, 2])
    if p_pdr is None:
        p_pdr = pick_best((labels == 2) & (preds == 2), probs[:, 2] + 0.05 * comp)

    p_resc = pick_best(
        (labels > 0) & (preds == labels) & (vis_preds != labels),
        probs[np.arange(len(labels)), labels] - vis_probs[np.arange(len(labels)), labels] + 0.05 * comp,
    )
    if p_resc is None:
        p_resc = pick_best((preds == labels) & (vis_preds != labels), probs[np.arange(len(labels)), labels])

    return [p_norm, p_npdr, p_pdr, p_resc]


# =============================================================================
# 3. MODULAR PANEL DRAWERS (UNIFIED PALETTE + HIGH-CONTRAST PRINT TYPOGRAPHY)
# =============================================================================
def plot_figure1_visual_xai(cases_info, cmap_name, out_base, ms_dir=None):
    """Fig. 6: Clean 4x3 Visual XAI Grid (Original | Grad-CAM++ | Multi-Scale LayerCAM)."""
    n_rows = len(cases_info)
    col_titles = ["Original Fundus", "Grad-CAM++", "Multi-Scale LayerCAM"]
    fig, axes = plt.subplots(n_rows, 3, figsize=(11.2, 3.45 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, info in enumerate(cases_info):
        axes[r, 0].imshow(info["orig_img"])
        vis_note = f"\n(Vis-Only: {CLASS_NAMES[info['vis_pred_label']]})" if "Rescued" in info["tag"] else ""
        axes[r, 0].set_ylabel(
            f"{info['tag']}\nTrue: {CLASS_NAMES[info['true_label']]}\n"
            f"Pred: {CLASS_NAMES[info['pred_label']]} ({info['pred_prob']*100:.1f}%){vis_note}\n"
            f"Age: {info['age_str']} | DM: {info['dm_str']}",
            fontsize=9.8, fontweight="bold", color="#0F172A", labelpad=12,
        )
        axes[r, 1].imshow(info["overlays"]["Grad-CAM++"])
        axes[r, 2].imshow(info["overlays"]["Multi-Scale LayerCAM"])

        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            for spine in axes[r, c].spines.values():
                spine.set_visible(False)
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=12.8, fontweight="bold", pad=10, color="#0F172A")

    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap(cmap_name), norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    fig.subplots_adjust(left=0.17, right=0.98, top=0.94, bottom=0.075, wspace=0.05, hspace=0.07)
    cbar_ax = fig.add_axes([0.44, 0.030, 0.48, 0.015])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["Low Attribution (0.0)", "Moderate (0.5)", "High Attribution (1.0)"])
    cbar.ax.tick_params(labelsize=9.8)
    cbar.outline.set_edgecolor("#94A3B8")

    save_pub_figure(fig, out_base, ms_dir, "Fig6_Visual_XAI", dpi=500)
    plt.close(fig)


def draw_panel_a_global_bar(ax, shap_values, active_indices, display_names, title="A. Global Clinical Feature Importance (SHAP)"):
    sv_act = shap_values[:, active_indices, :]
    names_act = [display_names[i] for i in active_indices]
    mean_abs = np.abs(sv_act).mean(axis=0)
    order = np.argsort(mean_abs.sum(axis=1))

    y = np.arange(len(names_act))
    bar_h = 0.27

    for c_idx, (cname, col) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        vals = mean_abs[order, c_idx]
        bars = ax.barh(
            y + (c_idx - 1) * bar_h, vals, height=bar_h,
            label=cname, color=col, alpha=0.95, edgecolor="white", linewidth=0.55,
        )
        for bar, v in zip(bars, vals):
            if v > 1e-4:
                ax.text(
                    v + mean_abs.max() * 0.018,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{v:.3f}", va="center", ha="left", fontsize=9.0, color="#1E293B", fontweight="bold",
                )

    ax.set_yticks(y)
    ax.set_yticklabels([names_act[i] for i in order], fontsize=10.6, fontweight="bold")
    ax.set_xlim(0, mean_abs.max() * 1.24)
    ax.set_xlabel("Mean |SHAP Value| (Log-Odds Contribution)", fontsize=10.6, fontweight="bold", labelpad=6)
    ax.set_title(title, fontsize=12.6, fontweight="bold", pad=32)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=False, fontsize=10.2, prop={"weight": "bold"})
    ax.grid(axis="x")
    style_axes(ax)


def draw_panel_b_beeswarm(ax_left, ax_right, cax, shap_values, raw_features, shap_masks, active_indices, display_names, prefix="B. "):
    """Plots ONLY observed (mask == 1) points per feature so N/A imputations never pollute x=0."""
    sv_act = shap_values[:, active_indices, :]
    raw_act = raw_features[:, active_indices]
    msk_act = shap_masks[:, active_indices]
    names_act = [display_names[i] for i in active_indices]

    sc = None
    for ax, c_idx, c_title in [
        (ax_left, 1, f"{prefix}Clinical Impact — NPDR"),
        (ax_right, 2, "Clinical Impact — PDR"),
    ]:
        sv_c = sv_act[:, :, c_idx]
        feat_order = np.argsort(np.abs(sv_c).mean(axis=0))
        rng = np.random.RandomState(42)

        for plot_y, f_i in enumerate(feat_order):
            obs = msk_act[:, f_i] > 0.5
            if obs.sum() == 0:
                continue
            vals = sv_c[obs, f_i]
            f_vals = raw_act[obs, f_i]
            fmin, fmax = np.nanpercentile(f_vals, 5), np.nanpercentile(f_vals, 95)
            f_norm = np.clip((f_vals - fmin) / max(fmax - fmin, 1e-8), 0.0, 1.0)
            jitter = rng.normal(0.0, 0.085, size=len(vals)).clip(-0.22, 0.22)
            sc = ax.scatter(
                vals, np.full_like(vals, plot_y) + jitter,
                c=f_norm, cmap="RdYlBu_r", s=26, alpha=0.85,
                edgecolors="white", linewidths=0.25,
            )

        ax.axvline(0.0, color="#334155", linestyle="--", linewidth=1.1, alpha=0.85)
        ax.set_yticks(np.arange(len(names_act)))
        ax.set_yticklabels([names_act[i] for i in feat_order], fontsize=10.2, fontweight="bold")
        ax.set_xlabel("SHAP Value (Shift in Class Logit)", fontsize=10.2, fontweight="bold", labelpad=6)
        ax.set_title(c_title, fontsize=12.2, fontweight="bold", pad=12)
        ax.grid(axis="x")
        style_axes(ax)

    if sc is not None:
        cbar = plt.colorbar(sc, cax=cax)
        cbar.set_ticks([0.0, 0.5, 1.0])
        cbar.set_ticklabels(["Low / No", "Mid", "High / Yes"])
        cbar.ax.tick_params(labelsize=9.6)
        cbar.set_label("Observed Feature Value", fontsize=10.2, fontweight="bold", labelpad=6)
        cbar.outline.set_edgecolor("#94A3B8")


def draw_panel_c_sankey(ax, sv_matrix, left_labels, title, subtitle=None):
    """Zero-overlap Sankey diagram using unified Steel-Teal / Amber / Crimson palette."""
    sv = np.asarray(sv_matrix, dtype=np.float64)
    mag = np.abs(sv)
    if mag.sum() < 1e-9:
        ax.axis("off")
        return

    feat_order = np.argsort(-mag.sum(axis=1))
    sv = sv[feat_order]
    mag = mag[feat_order]
    left_labels_sorted = [left_labels[i] for i in feat_order]

    keep = mag.sum(axis=1) > 1e-6
    sv = sv[keep]
    mag = mag[keep]
    left_labels_sorted = [left_labels_sorted[i] for i, k in enumerate(keep) if k]

    n_left, n_right = sv.shape
    norm_mag = mag / mag.sum()
    left_heights = norm_mag.sum(axis=1)
    right_heights = norm_mag.sum(axis=0)

    gap_l = 0.072
    total_span = 1.0 + gap_l * max(n_left - 1, 0)
    gap_r = (total_span - 1.0) / max(n_right - 1, 1)

    left_nodes, y_cursor = [], total_span
    for h in left_heights:
        left_nodes.append((y_cursor - h, y_cursor))
        y_cursor -= (h + gap_l)

    right_nodes, y_cursor = [], total_span
    for h in right_heights:
        right_nodes.append((y_cursor - h, y_cursor))
        y_cursor -= (h + gap_r)

    bar_w = 0.044
    x_l, x_r, ctrl = bar_w, 1.0 - bar_w, 0.38
    l_cur = [top for (_, top) in left_nodes]
    r_cur = [top for (_, top) in right_nodes]

    ribbons = []
    for i in range(n_left):
        for j in range(n_right):
            h = norm_mag[i, j]
            if h < 1e-5:
                continue
            y0_t, y0_b = l_cur[i], l_cur[i] - h
            l_cur[i] = y0_b
            y1_t, y1_b = r_cur[j], r_cur[j] - h
            r_cur[j] = y1_b
            ribbons.append((h, y0_t, y0_b, y1_t, y1_b, POS_COLOR if sv[i, j] >= 0 else NEG_COLOR))

    ribbons.sort(key=lambda r: -r[0])
    for h, y0_t, y0_b, y1_t, y1_b, col in ribbons:
        verts = [
            (x_l, y0_t), (x_l + ctrl, y0_t), (x_r - ctrl, y1_t), (x_r, y1_t),
            (x_r, y1_b), (x_r - ctrl, y1_b), (x_l + ctrl, y0_b), (x_l, y0_b), (x_l, y0_t),
        ]
        codes = [
            Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
            Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY,
        ]
        ax.add_patch(PathPatch(Path(verts, codes), facecolor=col, edgecolor="white", linewidth=0.6, alpha=0.76))

    for i, (y_b, y_t) in enumerate(left_nodes):
        h = max(y_t - y_b, 0.012)
        ax.add_patch(FancyBboxPatch(
            (0.0, y_b), bar_w, h, boxstyle="round,pad=0.0,rounding_size=0.008",
            facecolor=NODE_LEFT_COLOR, edgecolor="white", linewidth=0.8, zorder=4,
        ))
        ax.text(
            -0.028, 0.5 * (y_b + y_t), f"{left_labels_sorted[i]} ({100.0 * left_heights[i]:.1f}%)",
            va="center", ha="right", fontsize=10.3, fontweight="bold", color="#0F172A",
        )

    for j, (y_b, y_t) in enumerate(right_nodes):
        h = max(y_t - y_b, 0.012)
        ax.add_patch(FancyBboxPatch(
            (x_r, y_b), bar_w, h, boxstyle="round,pad=0.0,rounding_size=0.008",
            facecolor=CLASS_COLORS[j], edgecolor="white", linewidth=0.8, zorder=4,
        ))
        ax.text(
            1.028, 0.5 * (y_b + y_t), f"{CLASS_NAMES[j]}\n({100.0 * right_heights[j]:.1f}%)",
            va="center", ha="left", fontsize=10.8, fontweight="bold", color=CLASS_TEXT_COLORS[j],
        )

    ax.text(-0.028, total_span + 0.05, "Clinical Variables", ha="right", va="bottom", fontsize=10.8, fontweight="bold", color="#334155")
    ax.text(1.028, total_span + 0.05, "DR Classes", ha="left", va="bottom", fontsize=10.8, fontweight="bold", color="#334155")

    legend_handles = [
        Patch(facecolor=POS_COLOR, alpha=0.88, label="Positive SHAP (+Score)"),
        Patch(facecolor=NEG_COLOR, alpha=0.88, label="Negative SHAP (−Score)"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.48, 1.03), ncol=2, frameon=False, fontsize=10.2, prop={"weight": "bold"})

    ax.set_xlim(-0.78, 1.30)
    ax.set_ylim(-0.06, total_span + 0.30)
    ax.set_title(title, fontsize=12.6, fontweight="bold", pad=30 if subtitle else 16, color="#0F172A")
    if subtitle:
        ax.text(0.48, 1.015, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=9.8, color="#475569")
    ax.axis("off")


def draw_panel_d_multimodal_contribution(ax, test_cache, title="D. Multimodal Branch Contribution by DR Severity"):
    gate = test_cache["gate"]
    vis_l = test_cache["vis_logits"].numpy() if torch.is_tensor(test_cache["vis_logits"]) else test_cache["vis_logits"]
    mm_l = test_cache["mm_logits"].numpy() if torch.is_tensor(test_cache["mm_logits"]) else test_cache["mm_logits"]
    has_any = (test_cache["mask"].sum(axis=1, keepdims=True) > 0.5).astype(np.float32)
    mm_shift = mm_l * gate[None, :] * has_any
    labels = test_cache["labels"]

    ratio_per_class = []
    for c_idx in range(3):
        c_mask = labels == c_idx
        vis_norm = np.linalg.norm(vis_l[c_mask], axis=1)
        mm_norm = np.linalg.norm(mm_shift[c_mask], axis=1)
        ratio_per_class.append(100.0 * mm_norm / np.maximum(vis_norm + mm_norm, 1e-8))

    bp = ax.boxplot(
        ratio_per_class, tick_labels=CLASS_NAMES, patch_artist=True, showfliers=False,
        medianprops={"color": "#FFFFFF", "linewidth": 2.3},
        whiskerprops={"color": "#334155", "linewidth": 1.3},
        capprops={"color": "#334155", "linewidth": 1.3},
    )
    for patch, col in zip(bp["boxes"], CLASS_COLORS):
        patch.set_facecolor(col)
        patch.set_alpha(0.88)
        patch.set_edgecolor("#1E293B")
        patch.set_linewidth(1.1)

    for i, arr in enumerate(ratio_per_class, start=1):
        med = float(np.median(arr))
        ax.text(i + 0.28, med, f"{med:.1f}%", va="center", ha="left", fontsize=10.2, fontweight="bold", color="#0F172A")

    ax.set_xticklabels(CLASS_NAMES, fontsize=10.8, fontweight="bold")
    ax.set_ylabel("Multimodal Branch Contribution (%)", fontsize=10.8, fontweight="bold", labelpad=8)
    ax.set_title(title, fontsize=12.6, fontweight="bold", pad=14)
    ax.grid(axis="y")
    style_axes(ax)


def plot_figure2_combined_clinical_xai(
    sv_all, raw_shap_features, shap_masks, active_indices, display_names,
    global_dr_sv, test_cache, out_base, ms_dir=None,
):
    """Fig. 7: Cohesive 2x2 Clinical & Fusion XAI Composite (Tighter Canvas + Unified Palette)."""
    fig = plt.figure(figsize=(18.6, 11.4))
    gs_outer = GridSpec(2, 2, height_ratios=[1.0, 1.12], width_ratios=[1.0, 1.46], wspace=0.28, hspace=0.38, figure=fig)

    ax_a = fig.add_subplot(gs_outer[0, 0])
    draw_panel_a_global_bar(ax_a, sv_all, active_indices, display_names, title="A. Global Clinical Feature Importance (SHAP)")

    gs_b = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[0, 1], width_ratios=[1.0, 1.0, 0.048], wspace=0.76)
    draw_panel_b_beeswarm(
        fig.add_subplot(gs_b[0]), fig.add_subplot(gs_b[1]), fig.add_subplot(gs_b[2]),
        sv_all, raw_shap_features, shap_masks, active_indices, display_names, prefix="B. ",
    )

    ax_c = fig.add_subplot(gs_outer[1, 0])
    draw_panel_c_sankey(
        ax_c, global_dr_sv, [display_names[i] for i in active_indices],
        title="C. Clinical-to-DR Attribution Flow (DR Cohort)",
    )

    ax_d = fig.add_subplot(gs_outer[1, 1])
    draw_panel_d_multimodal_contribution(ax_d, test_cache, title="D. Multimodal Branch Contribution by DR Severity")

    save_pub_figure(fig, out_base, ms_dir, "Fig7_Clinical_Fusion_XAI", dpi=500)
    plt.close(fig)


def plot_supp_local_cases(local_cases, active_indices, col_names, display_names, out_base, ms_dir=None):
    """Supp. Fig. S3: Mask-aware 2x2 local SHAP plots with unified high-contrast Teal/Amber palette."""
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.8))
    axes = axes.reshape(-1)

    for ax, case in zip(axes, local_cases):
        c_idx = case["target_class"]
        sv_act = case["shap_vec"][active_indices, c_idx]
        order = np.argsort(np.abs(sv_act))

        y = np.arange(len(active_indices))
        vals_sorted = sv_act[order]
        colors = [POS_COLOR if v >= 0 else NEG_COLOR for v in vals_sorted]
        bars = ax.barh(y, vals_sorted, height=0.60, color=colors, alpha=0.92, edgecolor="white", linewidth=0.55)
        ax.axvline(0.0, color="#0F172A", linewidth=1.1)

        max_abs = max(np.abs(vals_sorted).max(), 1e-4)
        ax.set_xlim(-max_abs * 1.34, max_abs * 1.34)

        for bar, v in zip(bars, vals_sorted):
            if abs(v) < 1e-4:
                ax.text(max_abs * 0.03, bar.get_y() + bar.get_height() / 2.0, "0.000", va="center", ha="left", fontsize=8.8, color="#64748B")
            else:
                offset = max_abs * 0.03 if v >= 0 else -max_abs * 0.03
                ax.text(
                    v + offset, bar.get_y() + bar.get_height() / 2.0,
                    f"{v:+.3f}", va="center", ha=("left" if v >= 0 else "right"),
                    fontsize=9.2, fontweight="bold", color="#0F172A",
                )

        ylabels = [
            f"{display_names[active_indices[o]]} = {format_feature_value(col_names[active_indices[o]], case['raw_feats'][active_indices[o]], case['raw_mask'][active_indices[o]])}"
            for o in order
        ]
        ax.set_yticks(y)
        ax.set_yticklabels(ylabels, fontsize=9.8, fontweight="bold")
        ax.set_xlabel(f"Logit SHAP Contribution for {CLASS_NAMES[c_idx]}", fontsize=10.0, fontweight="bold", labelpad=6)
        ax.set_title(
            f"{case['tag']}  |  True: {CLASS_NAMES[case['true_label']]} → "
            f"Pred: {CLASS_NAMES[case['pred_label']]} ({case['pred_prob']*100:.1f}%)",
            fontsize=11.0, fontweight="bold", pad=10,
        )
        ax.grid(axis="x")
        style_axes(ax)

    legend_handles = [
        Patch(facecolor=POS_COLOR, label="Increases Target Class Score (+SHAP)"),
        Patch(facecolor=NEG_COLOR, label="Decreases Target Class Score (−SHAP)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False, fontsize=10.8, prop={"weight": "bold"})
    fig.subplots_adjust(left=0.23, right=0.97, top=0.91, bottom=0.07, wspace=0.66, hspace=0.40)
    save_pub_figure(fig, out_base, ms_dir, "Supp_Fig_S3_Local_SHAP_Cases", dpi=500)
    plt.close(fig)


# =============================================================================
# 4. QUANTITATIVE VISUAL FAITHFULNESS (16x16 Patch-Blur Deletion, Unified Palette)
# =============================================================================
def compute_patch_blur_faithfulness(model, cam_engine, img_mmap, test_global_idx, z_tab, mask_tab, labels, device, grid=14, n_rand=3):
    dr_idx = np.where(labels > 0)[0]
    rng = np.random.default_rng(42)
    p_size = 224 // grid
    n_patches = grid * grid
    fracs = np.linspace(0.0, 0.50, 11)

    ms_curves, gc_curves, rd_curves = [], [], []
    ms_aucs, gc_aucs, rd_aucs = [], [], []

    for i in tqdm(dr_idx, desc="Quantitative Patch-Blur Faithfulness (All DR Eyes)"):
        img_t = arr_to_norm_tensor(img_mmap[test_global_idx[i]], device)
        blur_t = gaussian_blur_tensor(img_t, kernel_size=31, sigma=10.0)
        tab_t = torch.tensor(z_tab[i:i + 1], dtype=torch.float32, device=device)
        msk_t = torch.tensor(mask_tab[i:i + 1], dtype=torch.float32, device=device)

        true_c = int(labels[i])
        with torch.no_grad():
            base_probs = torch.softmax(model(img_t, tab_t, msk_t).float(), dim=1)[0].cpu().numpy()
            pred_c = int(np.argmax(base_probs))
            target_c = pred_c if pred_c > 0 else true_c

        cams = cam_engine.compute(img_t, tab_t, msk_t, target_class=target_c)
        orders = {}
        for m_key in ("Multi-Scale LayerCAM", "Grad-CAM++"):
            ct = torch.tensor(cams[m_key], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            c224 = F.interpolate(ct, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
            pscores = c224.reshape(grid, p_size, grid, p_size).mean(axis=(1, 3)).reshape(-1)
            orders[m_key] = np.argsort(pscores)[::-1]

        rand_orders = [rng.permutation(n_patches) for _ in range(n_rand)]

        def eval_order(ord_arr, f_val):
            k = int(round(f_val * n_patches))
            if k == 0:
                return float(base_probs[target_c])
            mg = np.zeros(n_patches, dtype=np.float32)
            mg[ord_arr[:k]] = 1.0
            m2d = np.repeat(np.repeat(mg.reshape(grid, grid), p_size, axis=0), p_size, axis=1)
            mt = torch.from_numpy(m2d).to(device).view(1, 1, 224, 224)
            pert = img_t * (1.0 - mt) + blur_t * mt
            return float(torch.softmax(model(pert, tab_t, msk_t).float(), dim=1)[0, target_c].item())

        c_ms, c_gc, c_rd = [], [], []
        with torch.no_grad():
            for f in fracs:
                c_ms.append(eval_order(orders["Multi-Scale LayerCAM"], f))
                c_gc.append(eval_order(orders["Grad-CAM++"], f))
                c_rd.append(float(np.mean([eval_order(ro, f) for ro in rand_orders])))

        ms_curves.append(c_ms)
        gc_curves.append(c_gc)
        rd_curves.append(c_rd)
        ms_aucs.append(float(TRAPZ_FN(c_ms, fracs) / fracs[-1]))
        gc_aucs.append(float(TRAPZ_FN(c_gc, fracs) / fracs[-1]))
        rd_aucs.append(float(TRAPZ_FN(c_rd, fracs) / fracs[-1]))

    df_f = pd.DataFrame({
        "test_idx": dr_idx,
        "true_class": labels[dr_idx],
        "ms_layercam_auc": ms_aucs,
        "gradcampp_auc": gc_aucs,
        "random_auc": rd_aucs,
    })
    return df_f, fracs, np.mean(ms_curves, axis=0), np.mean(gc_curves, axis=0), np.mean(rd_curves, axis=0)


def plot_supp_faithfulness(df_f, fracs, ms_c, gc_c, rd_c, out_base, ms_dir=None):
    """Supp. Fig. S2: Patch-Blur Deletion curve using unified Navy / Teal / Slate palette."""
    fig, ax = plt.subplots(figsize=(7.8, 4.9))
    ax.plot(fracs * 100, ms_c, "o-", lw=2.5, ms=6.2, color="#1F4E79", markeredgecolor="white", markeredgewidth=0.6,
            label=f"Multi-Scale LayerCAM (AUC = {df_f['ms_layercam_auc'].mean():.4f})")
    ax.plot(fracs * 100, gc_c, "s-", lw=2.1, ms=5.8, color="#3F9B99", markeredgecolor="white", markeredgewidth=0.6,
            label=f"Grad-CAM++ (AUC = {df_f['gradcampp_auc'].mean():.4f})")
    ax.plot(fracs * 100, rd_c, "^--", lw=1.9, ms=5.8, color="#64748B",
            label=f"Random Patch Blur (AUC = {df_f['random_auc'].mean():.4f})")
    ax.fill_between(fracs * 100, ms_c, rd_c, color="#9CC2D5", alpha=0.24)

    ax.set_xlabel("Top-Attributed Retinal Area Blurred (%)", fontsize=10.6, fontweight="bold", labelpad=6)
    ax.set_ylabel("Mean Target DR Probability", fontsize=10.6, fontweight="bold", labelpad=6)
    ax.set_title("Quantitative Visual Faithfulness (16×16 Patch-Blur Deletion, DR Eyes n = 110)", fontsize=11.4, fontweight="bold", pad=12)
    ax.legend(loc="lower left", frameon=False, fontsize=9.6, prop={"weight": "bold"})
    ax.grid(True)
    style_axes(ax)
    plt.tight_layout()
    save_pub_figure(fig, out_base, ms_dir, "Supp_Fig_S2_Visual_Faithfulness", dpi=500)
    plt.close(fig)


# =============================================================================
# 5. MAIN EXECUTION
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Publication-Grade V5 XAI Suite (Unified Manuscript Palette)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label_percent", type=float, default=100.0)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--custom_cases", type=int, nargs=4, default=None, help="4 test positions: Normal NPDR PDR MM-Rescued")
    parser.add_argument("--shap_normal_samples", type=int, default=120)
    parser.add_argument("--cam_cmap", type=str, default="jet")
    parser.add_argument("--skip_faithfulness", action="store_true")
    parser.add_argument("--replot_only", action="store_true", help="Fast replot from saved xai_plot_cache.npz")
    args = parser.parse_args()

    with open(os.path.join(CURRENT_DIR, "config_v5.yaml"), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    pct_str = str(int(args.label_percent)) if args.label_percent.is_integer() else str(args.label_percent)
    exp_root = resolve_project_path(config["finetuning"]["save_dir"])
    base_v5_dir = os.path.dirname(exp_root)
    if args.checkpoint:
        ckpt_path = resolve_project_path(args.checkpoint)
    else:
        ckpt_path = os.path.join(exp_root, "ssl_v5", f"percent_{pct_str}", f"best_ssl_v5_p{pct_str}_seed_{args.seed}.pth")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    out_dir = os.path.join(base_v5_dir, f"xai_paper_v5_p{pct_str}_s{args.seed}")
    ms_dir = os.path.join(base_v5_dir, "manuscript_figures")
    panels_dir = os.path.join(out_dir, "individual_panels")
    cams_dir = os.path.join(out_dir, "individual_cams")
    cache_npz = os.path.join(out_dir, "xai_plot_cache.npz")
    os.makedirs(panels_dir, exist_ok=True)
    os.makedirs(cams_dir, exist_ok=True)
    os.makedirs(ms_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_cfg = config["dataset"]
    full_df = verify_and_load_master_split_v5(resolve_project_path(ds_cfg["csv_path"]))
    scaler_tab = fit_train_only_scaler_v5(full_df)
    img_mmap = build_or_open_image_cache(
        full_df,
        resolve_project_path(ds_cfg["img_dir"]),
        resolve_project_path(ds_cfg.get("image_cache_npy", "data/processed/brset_224_uint8.npy")),
        img_size=int(ds_cfg["finetune_image_size"]),
    )

    train_df = full_df[full_df["split"] == "train"].reset_index(drop=True)
    raw_tr, mask_tr, _, _ = parse_clinical_dataframe_v5(train_df)
    train_z = scaler_tab.transform(raw_tr, mask_tr)

    test_global_idx = full_df.index[full_df["split"] == "test"].to_numpy()
    test_df = full_df.iloc[test_global_idx].reset_index(drop=True)
    img_col = detect_image_column(test_df)
    raw_test, mask_test, labels_test, _ = parse_clinical_dataframe_v5(test_df)
    test_z = scaler_tab.transform(raw_test, mask_test)
    test_ds = FastMmapBRSETDatasetV5(test_df, test_global_idx, img_mmap, scaler_tab, is_train=False, modality_dropout_p=0.0)

    col_names = list(TABULAR_COLS_V5)
    display_names = [FEATURE_DISPLAY_NAMES.get(c, c) for c in col_names]
    active_indices = list(range(len(col_names)))

    model = BRSETClassifierV5(config, fusion_mode="full", pretrained_vision=False).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # 1. Full Test Inference Cache
    test_cache = run_full_test_inference_v5(model, test_ds, device)
    labels = test_cache["labels"]

    # 2. Case Selection & Fig. 6 (Visual XAI)
    chosen_pos = list(args.custom_cases) if args.custom_cases is not None else auto_select_4_cases(test_cache, raw_test, mask_test, test_df["patient_id"].values)
    print(f"🎯 Selected 4 Test Positions (Normal, NPDR, PDR, MM-Rescued): {chosen_pos}")

    tags = ["Case 1 (Normal)", "Case 2 (NPDR)", "Case 3 (PDR)", "Case 4 (MM-Rescued)"]
    selected_cases = [(int(p), tag, int(labels[int(p)])) for p, tag in zip(chosen_pos, tags)]

    cam_engine = MultimodalVisualCAMV5(model, device)
    cases_visual_info, records = [], []

    for pos, tag, target_cls in selected_cases:
        sample = test_ds[pos]
        cams = cam_engine.compute(
            sample["image"].unsqueeze(0),
            sample["tabular_clean"].unsqueeze(0),
            sample["mask_clean"].unsqueeze(0),
            target_class=target_cls,
        )
        orig_rgb = np.array(img_mmap[test_global_idx[pos]], copy=True).astype(np.float32) / 255.0
        overlays = {}
        safe_tag = tag.replace(" ", "_").replace("(", "").replace(")", "").lower()
        Image.fromarray((orig_rgb * 255).astype(np.uint8)).save(os.path.join(cams_dir, f"{safe_tag}_original.png"))

        for m_name, cam_map in cams.items():
            ov, _ = overlay_cam_on_image(orig_rgb, cam_map, alpha=0.45, cmap_name=args.cam_cmap, gamma=1.15)
            overlays[m_name] = ov
            safe_m = m_name.replace("+", "pp").replace("-", "").replace(" ", "_").lower()
            Image.fromarray((ov * 255).astype(np.uint8)).save(os.path.join(cams_dir, f"{safe_tag}_{safe_m}.png"))

        raw_f = raw_test[pos]
        raw_m = mask_test[pos]
        cases_visual_info.append({
            "pos": pos, "tag": tag, "target_class": target_cls,
            "true_label": int(labels[pos]),
            "pred_label": int(test_cache["full_preds"][pos]),
            "vis_pred_label": int(test_cache["vis_preds"][pos]),
            "pred_prob": float(test_cache["full_probs"][pos, test_cache["full_preds"][pos]]),
            "orig_img": orig_rgb, "overlays": overlays,
            "raw_feats": raw_f, "raw_mask": raw_m,
            "age_str": format_feature_value("patient_age", raw_f[0], raw_m[0]),
            "dm_str": format_feature_value("diabetes_time_y", raw_f[3], raw_m[3]),
        })
        records.append({
            "tag": tag, "test_pos": pos,
            "image_id": str(test_df.loc[pos, img_col]),
            "patient_id": int(test_df.loc[pos, "patient_id"]),
            "camera": str(test_df.loc[pos, "camera"]),
            "true_class": CLASS_NAMES[int(labels[pos])],
            "vis_only_pred": CLASS_NAMES[int(test_cache["vis_preds"][pos])],
            "multimodal_pred": CLASS_NAMES[int(test_cache["full_preds"][pos])],
            "confidence": round(float(test_cache["full_probs"][pos, test_cache["full_preds"][pos]]), 4),
        })

    plot_figure1_visual_xai(cases_visual_info, args.cam_cmap, os.path.join(out_dir, "fig_paper_1_visual_xai"), ms_dir=ms_dir)
    cases_df = pd.DataFrame(records)
    cases_df.to_csv(os.path.join(out_dir, "paper_selected_cases.csv"), index=False)

    # 3 & 4. Load from cache if --replot_only and cache exists, else compute & save cache
    if args.replot_only and os.path.exists(cache_npz):
        print(f"⚡ Loading cached SHAP & Faithfulness arrays from: {cache_npz}")
        c_data = np.load(cache_npz, allow_pickle=True)
        sv_all = c_data["sv_all"]
        shap_positions = c_data["shap_positions"]
        has_faith = bool(c_data["has_faith"])
        if has_faith:
            fracs = c_data["fracs"]
            ms_c, gc_c, rd_c = c_data["ms_c"], c_data["gc_c"], c_data["rd_c"]
            df_f = pd.read_csv(os.path.join(out_dir, "visual_faithfulness_patch_blur.csv"))
    else:
        has_faith = not args.skip_faithfulness
        if has_faith:
            df_f, fracs, ms_c, gc_c, rd_c = compute_patch_blur_faithfulness(
                model, cam_engine, img_mmap, test_global_idx, test_z, mask_test, labels_test, device
            )
            df_f.to_csv(os.path.join(out_dir, "visual_faithfulness_patch_blur.csv"), index=False)
        else:
            df_f = pd.DataFrame()
            fracs = ms_c = gc_c = rd_c = np.array([])

        rng = np.random.RandomState(42)
        pos_npdr = np.where(labels == 1)[0]
        pos_pdr = np.where(labels == 2)[0]
        pos_norm = np.where(labels == 0)[0]
        sampled_norm = rng.choice(pos_norm, size=min(args.shap_normal_samples, len(pos_norm)), replace=False)
        shap_positions = np.unique(np.concatenate([pos_npdr, pos_pdr, sampled_norm, np.array(chosen_pos, dtype=int)]))

        sv_all = compute_mask_aware_shap_v5(
            model=model, test_cache=test_cache, selected_positions=shap_positions,
            train_z=train_z, train_mask=mask_tr, device=device, bg_samples=60, nsamples=256,
        )
        np.savez_compressed(
            cache_npz, sv_all=sv_all, shap_positions=shap_positions,
            has_faith=np.array(has_faith), fracs=fracs, ms_c=ms_c, gc_c=gc_c, rd_c=rd_c,
        )

    cam_engine.remove()

    # Plot Supp Fig S2 (Faithfulness)
    faith_lines = []
    if has_faith and len(df_f) > 0:
        plot_supp_faithfulness(df_f, fracs, ms_c, gc_c, rd_c, os.path.join(panels_dir, "supp_visual_faithfulness"), ms_dir=ms_dir)
        _, p_ms = sp_stats.wilcoxon(df_f["random_auc"] - df_f["ms_layercam_auc"])
        _, p_gc = sp_stats.wilcoxon(df_f["random_auc"] - df_f["gradcampp_auc"])
        faith_lines = [
            "## 1. Quantitative Patch-Blur Visual Faithfulness (All 110 DR Test Eyes)\n",
            f"- **Multi-Scale LayerCAM Deletion AUC (0–50%):** `{df_f['ms_layercam_auc'].mean():.4f} ± {df_f['ms_layercam_auc'].std(ddof=1):.4f}` (vs Random: `{(df_f['random_auc'] - df_f['ms_layercam_auc']).mean():+.4f}`, Wilcoxon $p = {p_ms:.3e}$)",
            f"- **Grad-CAM++ Deletion AUC (0–50%):** `{df_f['gradcampp_auc'].mean():.4f} ± {df_f['gradcampp_auc'].std(ddof=1):.4f}` (vs Random: `{(df_f['random_auc'] - df_f['gradcampp_auc']).mean():+.4f}`, Wilcoxon $p = {p_gc:.3e}$)",
            f"- **Random Patch-Blur Deletion AUC (0–50%, 3 repeats):** `{df_f['random_auc'].mean():.4f} ± {df_f['random_auc'].std(ddof=1):.4f}`\n",
        ]

    pos_to_shap_idx = {int(p): i for i, p in enumerate(shap_positions)}
    raw_shap_features = raw_test[shap_positions]
    shap_masks = mask_test[shap_positions]

    shap_rows = []
    for f_i in active_indices:
        obs_m = shap_masks[:, f_i] > 0.5
        shap_rows.append({
            "feature": display_names[f_i],
            "n_obs_in_shap": int(obs_m.sum()),
            "mean_abs_logit_shap_normal": round(float(np.abs(sv_all[:, f_i, 0]).mean()), 4),
            "mean_abs_logit_shap_npdr": round(float(np.abs(sv_all[:, f_i, 1]).mean()), 4),
            "mean_abs_logit_shap_pdr": round(float(np.abs(sv_all[:, f_i, 2]).mean()), 4),
            "obs_only_mean_abs_npdr": round(float(np.abs(sv_all[obs_m, f_i, 1]).mean()), 4) if obs_m.any() else 0.0,
            "obs_only_mean_abs_pdr": round(float(np.abs(sv_all[obs_m, f_i, 2]).mean()), 4) if obs_m.any() else 0.0,
        })
    shap_df = pd.DataFrame(shap_rows)
    shap_df.to_csv(os.path.join(out_dir, "shap_global_importance_mask_aware.csv"), index=False)

    # 5. Fig. 7 (Combined 2x2) + Individual Panels + Supp Fig S3
    dr_mask_in_shap = labels[shap_positions] > 0
    global_dr_sv = sv_all[dr_mask_in_shap][:, active_indices, :].mean(axis=0)

    plot_figure2_combined_clinical_xai(
        sv_all=sv_all,
        raw_shap_features=raw_shap_features,
        shap_masks=shap_masks,
        active_indices=active_indices,
        display_names=display_names,
        global_dr_sv=global_dr_sv,
        test_cache=test_cache,
        out_base=os.path.join(out_dir, "fig_paper_2_clinical_xai_combined"),
        ms_dir=ms_dir,
    )

    # Standalone Panel A
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    draw_panel_a_global_bar(ax, sv_all, active_indices, display_names, title="Global Clinical Feature Importance (Multimodal SSL V5)")
    plt.tight_layout()
    fig.savefig(os.path.join(panels_dir, "panel_A_shap_global_bar.png"), dpi=500, bbox_inches="tight")
    plt.close(fig)

    # Standalone Panel B
    fig = plt.figure(figsize=(16.5, 5.6))
    gs = GridSpec(1, 3, width_ratios=[1.0, 1.0, 0.038], wspace=0.52, figure=fig)
    draw_panel_b_beeswarm(
        fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2]),
        sv_all, raw_shap_features, shap_masks, active_indices, display_names, prefix="",
    )
    fig.subplots_adjust(left=0.14, right=0.92, top=0.88, bottom=0.14)
    fig.savefig(os.path.join(panels_dir, "panel_B_shap_beeswarm.png"), dpi=500, bbox_inches="tight")
    plt.close(fig)

    # Standalone Panel C (Global DR Sankey)
    fig, ax = plt.subplots(figsize=(13.5, 7.0))
    draw_panel_c_sankey(
        ax, global_dr_sv, [display_names[i] for i in active_indices],
        title="Global Clinical-to-DR Attribution Flow (Permutation SHAP)",
        subtitle="Mean Signed Logit-Space Attribution Across Test DR Patients (NPDR + PDR)",
    )
    fig.savefig(os.path.join(panels_dir, "panel_C_shap_sankey_global.png"), dpi=500, bbox_inches="tight")
    plt.close(fig)

    # Standalone Panel C Alternative (Case 4 MM-Rescued Patient Sankey)
    local_cases = [{**c, "shap_vec": sv_all[pos_to_shap_idx[c["pos"]]]} for c in cases_visual_info]
    c4 = local_cases[3]
    c4_labels = [
        f"{display_names[i]} = {format_feature_value(col_names[i], c4['raw_feats'][i], c4['raw_mask'][i])}"
        for i in active_indices
    ]
    fig, ax = plt.subplots(figsize=(13.5, 7.0))
    draw_panel_c_sankey(
        ax, c4["shap_vec"][active_indices, :], c4_labels,
        title="Patient-Level Clinical Attribution Flow — Case 4 (MM-Rescued)",
        subtitle=(
            f"True: {CLASS_NAMES[c4['true_label']]}  |  Vision-Only: {CLASS_NAMES[c4['vis_pred_label']]}  →  "
            f"Multimodal: {CLASS_NAMES[c4['pred_label']]} ({c4['pred_prob']*100:.1f}%)"
        ),
    )
    fig.savefig(os.path.join(panels_dir, "panel_C_alt_sankey_rescued.png"), dpi=500, bbox_inches="tight")
    plt.close(fig)

    # Standalone Panel D
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    draw_panel_d_multimodal_contribution(ax, test_cache, title="Multimodal Branch Contribution by DR Severity")
    plt.tight_layout()
    fig.savefig(os.path.join(panels_dir, "panel_D_multimodal_contribution.png"), dpi=500, bbox_inches="tight")
    plt.close(fig)

    # Supp Fig S3 (Local SHAP 2x2)
    plot_supp_local_cases(local_cases, active_indices, col_names, display_names, os.path.join(panels_dir, "supp_local_shap_cases"), ms_dir=ms_dir)

    # Markdown summary
    def to_md(df_in):
        cols = list(df_in.columns)
        out = ["| " + " | ".join(cols) + " |", "| " + " | ".join([":---"] * len(cols)) + " |"]
        for _, r in df_in.iterrows():
            out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return "\n".join(out)

    md_lines = [f"# Multimodal XAI Summary — V5 (Unified Palette Suite | {pct_str}% | Seed {args.seed})\n"]
    md_lines.extend(faith_lines)
    md_lines.append("## 2. Global Mask-Aware Logit-Space SHAP Importance\n")
    md_lines.append(to_md(shap_df))
    md_lines.append("\n## 3. Selected 4 Paper Cases\n")
    md_lines.append(to_md(cases_df))
    with open(os.path.join(out_dir, "xai_v5_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print("\n" + "=" * 72)
    print("🎉 UNIFIED V5 PUBLICATION XAI FIGURES GENERATED!")
    print(f"   • Original XAI folder  : {out_dir}")
    print(f"   • Manuscript figures   : {ms_dir}")
    print(f"     - Fig6_Visual_XAI.{{png,svg,pdf}}")
    print(f"     - Fig7_Clinical_Fusion_XAI.{{png,svg,pdf}}")
    print(f"     - Supp_Fig_S2_Visual_Faithfulness.{{png,svg,pdf}}")
    print(f"     - Supp_Fig_S3_Local_SHAP_Cases.{{png,svg,pdf}}")
    print("=" * 72)


if __name__ == "__main__":
    main()
