import os
import sys
import argparse
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
sys.path.insert(0, CURRENT_DIR)

from dataset_v5 import verify_and_load_master_split_v5, fit_train_only_scaler_v5, parse_clinical_dataframe_v5
from models_v5 import BRSETClassifierV5
from train_experiment_v5 import build_or_open_image_cache, FastMmapBRSETDatasetV5

CLASS_NAMES = ["Normal", "NPDR", "PDR"]


def resolve_project_path(rel_path: str) -> str:
    return rel_path if os.path.isabs(rel_path) else os.path.join(PROJECT_ROOT, rel_path)


def overlay_jet(img_rgb_float, cam_2d, alpha=0.45, gamma=1.15):
    H, W = img_rgb_float.shape[:2]
    cam_t = torch.tensor(cam_2d, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    cam_r = F.interpolate(cam_t, size=(H, W), mode="bicubic", align_corners=False)[0, 0].numpy()
    cam_r = np.clip(cam_r, 0.0, None)
    cmin, cmax = cam_r.min(), cam_r.max()
    cam_n = (cam_r - cmin) / (cmax - cmin) if (cmax - cmin > 1e-8) else np.zeros_like(cam_r)
    cam_n = np.power(cam_n, gamma)

    retinal_mask = (img_rgb_float.mean(axis=2) > 0.05).astype(np.float32)
    heatmap = plt.get_cmap("jet")(cam_n)[:, :, :3]
    blended = (1.0 - alpha) * img_rgb_float + alpha * heatmap
    blended = np.where(retinal_mask[:, :, None] > 0, blended, img_rgb_float)
    return np.clip(blended, 0.0, 1.0)


class QuickMultiScaleLayerCAMV5:
    def __init__(self, model: BRSETClassifierV5, device):
        self.model = model
        self.device = device
        self.a4 = self.g4 = self.a3 = self.g3 = None
        self.h4 = model.ssl_base.vision_encoder.backbone[7].register_forward_hook(self._hook4)
        self.h3 = model.ssl_base.vision_encoder.backbone[6].register_forward_hook(self._hook3)

    def _hook4(self, m, inp, out):
        self.a4 = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "g4", g))

    def _hook3(self, m, inp, out):
        self.a3 = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "g3", g))

    def remove(self):
        self.h4.remove()
        self.h3.remove()

    def __call__(self, img, tab, msk, target_cls: int):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        img_in = img.to(self.device).requires_grad_(True)
        logits = self.model(img_in, tab.to(self.device), msk.to(self.device))
        logits[0, target_cls].backward()

        c4 = F.relu((F.relu(self.g4[0].detach().float()) * self.a4[0].detach().float()).sum(dim=0))
        c3 = F.relu((F.relu(self.g3[0].detach().float()) * self.a3[0].detach().float()).sum(dim=0))
        c4_up = F.interpolate(c4.unsqueeze(0).unsqueeze(0), size=c3.shape, mode="bilinear", align_corners=False)[0, 0]
        c3_n = c3 / (c3.max() + 1e-8)
        c4_n = c4_up / (c4_up.max() + 1e-8)
        cam = 0.50 * c4_n + 0.50 * (c3_n * torch.sqrt(c4_n + 1e-6))
        cam_np = cam.cpu().numpy()
        return (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)


def fmt_meta_v5(raw_f, msk):
    # [age, sex, diabetes, diabetes_time_y, insuline, hypertension, diabetes_type1]
    age = f"{raw_f[0]:.0f}y" if msk[0] > 0.5 else "N/A"
    dm_h = ("Y" if raw_f[2] >= 0.5 else "N") if msk[2] > 0.5 else "N/A"
    dm_y = f"{raw_f[3]:.0f}y" if msk[3] > 0.5 else "N/A"
    ins = ("Y" if raw_f[4] >= 0.5 else "N") if msk[4] > 0.5 else "N/A"
    htn = ("Y" if raw_f[5] >= 0.5 else "N") if msk[5] > 0.5 else "N/A"
    return f"Age:{age} | DM:{dm_h}({dm_y}) | Ins:{ins} | HTN:{htn}"


def sample_distinct_patients(indices, patient_ids, completeness, n=10, seed=42):
    """Prioritizes clinically complete records with randomized tie-breaking across distinct patients."""
    if len(indices) == 0:
        return []
    rng = np.random.RandomState(seed)
    tie_break = rng.rand(len(indices))
    order = np.lexsort((tie_break, -completeness[indices]))
    picked, seen_pats = [], set()
    for idx_i in order:
        pos = int(indices[idx_i])
        pid = patient_ids[pos]
        if pid not in seen_pats:
            picked.append(pos)
            seen_pats.add(pid)
        if len(picked) == n:
            break
    return picked


def main():
    parser = argparse.ArgumentParser(description="Pick Representative XAI Cases for V5")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label_percent", type=float, default=100.0)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--n_per_class", type=int, default=10)
    parser.add_argument("--sample_seed", type=int, default=42)
    args = parser.parse_args()

    with open(os.path.join(CURRENT_DIR, "config_v5.yaml"), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    pct_str = str(int(args.label_percent)) if args.label_percent.is_integer() else str(args.label_percent)
    exp_root = resolve_project_path(config["finetuning"]["save_dir"])
    if args.checkpoint:
        ckpt_path = resolve_project_path(args.checkpoint)
    else:
        ckpt_path = os.path.join(exp_root, "ssl_v5", f"percent_{pct_str}", f"best_ssl_v5_p{pct_str}_seed_{args.seed}.pth")

    out_dir = os.path.join(os.path.dirname(exp_root), f"xai_paper_v5_p{pct_str}_s{args.seed}", "candidate_sheets")
    os.makedirs(out_dir, exist_ok=True)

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

    test_global_idx = full_df.index[full_df["split"] == "test"].to_numpy()
    test_df = full_df.iloc[test_global_idx].reset_index(drop=True)
    test_ds = FastMmapBRSETDatasetV5(test_df, test_global_idx, img_mmap, scaler_tab, is_train=False, modality_dropout_p=0.0)
    raw_tab, mask_tab, labels, _ = parse_clinical_dataframe_v5(test_df)
    patient_ids = test_df["patient_id"].values

    model = BRSETClassifierV5(config, fusion_mode="full", pretrained_vision=False).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
    full_probs_all, vis_preds_all = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Scanning V5 Test Set"):
            imgs = batch["image"].to(device, non_blocking=True)
            tabs = batch["tabular_clean"].to(device, non_blocking=True)
            msks = batch["mask_clean"].to(device, non_blocking=True)
            logits, vis_l, _, _ = model.forward_detailed(imgs, tabs, msks)
            full_probs_all.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            vis_preds_all.append(torch.argmax(vis_l.float(), dim=1).cpu().numpy())

    probs = np.concatenate(full_probs_all, axis=0)
    preds = np.argmax(probs, axis=1)
    vis_preds = np.concatenate(vis_preds_all, axis=0)
    comp = mask_tab.sum(axis=1)

    groups = {
        "normal": np.where((labels == 0) & (preds == 0) & (probs[:, 0] > 0.85))[0],
        "npdr": np.where((labels == 1) & (preds == 1) & (probs[:, 1] > 0.70))[0],
        "pdr": np.where((labels == 2) & (preds == 2) & (probs[:, 2] > 0.75))[0],
        "rescued": np.where((vis_preds != labels) & (preds == labels) & (labels > 0))[0],
    }

    cam_fn = QuickMultiScaleLayerCAMV5(model, device)

    for g_name, pool in groups.items():
        picked = sample_distinct_patients(pool, patient_ids, comp, n=args.n_per_class, seed=args.sample_seed)
        if not picked:
            print(f"⚠️ No candidates found for group: {g_name}")
            continue

        n_pairs = len(picked)
        n_rows = int(np.ceil(n_pairs / 2))
        fig, axes = plt.subplots(n_rows, 4, figsize=(15.5, 3.6 * n_rows), dpi=180)
        axes = np.array(axes).reshape(n_rows, 4)

        for idx_p, pos in enumerate(picked):
            r = idx_p // 2
            c_base = (idx_p % 2) * 2
            sample = test_ds[pos]
            orig = np.array(img_mmap[test_global_idx[pos]], copy=True).astype(np.float32) / 255.0
            t_cls = int(labels[pos])
            cam_map = cam_fn(sample["image"].unsqueeze(0), sample["tabular_clean"].unsqueeze(0), sample["mask_clean"].unsqueeze(0), t_cls)
            ov = overlay_jet(orig, cam_map)

            meta_txt = fmt_meta_v5(raw_tab[pos], mask_tab[pos])
            title_l = f"pos={pos} | True:{CLASS_NAMES[t_cls]} (Vis:{CLASS_NAMES[vis_preds[pos]]})"
            title_r = f"MM:{CLASS_NAMES[preds[pos]]} ({probs[pos, preds[pos]]*100:.1f}%) | {meta_txt}"

            axes[r, c_base].imshow(orig)
            axes[r, c_base].set_title(title_l, fontsize=8.5, fontweight="bold")
            axes[r, c_base + 1].imshow(ov)
            axes[r, c_base + 1].set_title(title_r, fontsize=7.6)

        for ax in axes.ravel():
            ax.axis("off")

        fig.suptitle(f"V5 Candidates: {g_name.upper()} (Original | Multi-Scale LayerCAM)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        save_p = os.path.join(out_dir, f"candidates_{g_name}.jpg")
        plt.savefig(save_p, dpi=180, bbox_inches="tight", pil_kwargs={"quality": 92})
        plt.close(fig)
        print(f"✅ Saved {len(picked)} pairs -> {save_p}")

    cam_fn.remove()


if __name__ == "__main__":
    main()