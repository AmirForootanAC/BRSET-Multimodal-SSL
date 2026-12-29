import os
import sys
import copy
import random
import argparse
import warnings
warnings.filterwarnings("ignore")

import yaml
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)
from sklearn.preprocessing import label_binarize

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
sys.path.insert(0, CURRENT_DIR)

from dataset_v5 import (
    verify_and_load_master_split_v5,
    fit_train_only_scaler_v5,
    subset_train_indices_v5,
    parse_clinical_dataframe_v5,
    detect_image_column,
    TABULAR_COLS_V5,
)
from models_v5 import (
    BRSETClassifierV5,
    ImageOnlyResNet50V5,
    TabularOnlyFTTransformerV5,
)

CLASS_NAMES = ["Normal", "NPDR", "PDR"]
VALID_MODELS = ["ssl_v5", "sup_mm", "weighted_rn50", "ssl_concat", "tab_only", "vanilla_rn50"]

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_project_path(rel_path: str) -> str:
    return rel_path if os.path.isabs(rel_path) else os.path.join(PROJECT_ROOT, rel_path)


def build_or_open_image_cache(full_df: pd.DataFrame, img_dir: str, cache_npy: str, img_size: int = 224) -> np.ndarray:
    """
    Builds a single memory-mapped (N, 224, 224, 3) uint8 image archive (~2.28 GB) ONCE (~20s),
    eliminating 100% of JPEG decoding and disk I/O bottlenecks across all 120 runs.
    """
    if os.path.exists(cache_npy):
        arr = np.load(cache_npy, mmap_mode="r")
        if arr.shape == (len(full_df), img_size, img_size, 3) and arr.dtype == np.uint8:
            return arr

    os.makedirs(os.path.dirname(os.path.abspath(cache_npy)), exist_ok=True)
    tmp_npy = cache_npy + ".tmp.npy"
    img_col = detect_image_column(full_df)
    img_names = full_df[img_col].astype(str).str.strip().values

    mmap_arr = np.lib.format.open_memmap(
        tmp_npy, mode="w+", dtype=np.uint8, shape=(len(full_df), img_size, img_size, 3)
    )
    for i, name in enumerate(tqdm(img_names, desc="⚡ Building 1-Time 224x224 Image Cache (~20s)")):
        fn = name if any(name.lower().endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".bmp")) else f"{name}.jpg"
        with Image.open(os.path.join(img_dir, fn)) as im:
            im_rgb = im.convert("RGB").resize((img_size, img_size), resample=Image.BILINEAR)
            mmap_arr[i] = np.asarray(im_rgb, dtype=np.uint8)
    mmap_arr.flush()
    del mmap_arr
    os.replace(tmp_npy, cache_npy)
    return np.load(cache_npy, mmap_mode="r")


class FastMmapBRSETDatasetV5(Dataset):
    """Zero-disk-I/O dataset backed by memory-mapped pre-resized uint8 image array."""

    def __init__(
        self,
        sub_df: pd.DataFrame,
        global_indices: np.ndarray,
        img_mmap: np.ndarray,
        scaler,
        is_train: bool = True,
        modality_dropout_p: float = 0.0,
        skip_images: bool = False,
    ):
        self.sub_df = sub_df.reset_index(drop=True)
        self.global_indices = np.asarray(global_indices, dtype=np.int64)
        self.img_mmap = img_mmap
        self.is_train = bool(is_train)
        self.modality_dropout_p = float(modality_dropout_p)
        self.skip_images = bool(skip_images)

        self.raw_tabular, self.missing_mask, self.labels, self.has_comorb = parse_clinical_dataframe_v5(self.sub_df)
        self.tabular_data = scaler.transform(self.raw_tabular, self.missing_mask)
        self.patient_ids = self.sub_df["patient_id"].values

        self.train_pil_tf = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.sub_df)

    def __getitem__(self, idx: int):
        if self.skip_images:
            img_t = torch.empty(0)
        else:
            arr = self.img_mmap[self.global_indices[idx]]
            if self.is_train:
                img_t = self.train_pil_tf(Image.fromarray(arr))
            else:
                img_t = (torch.from_numpy(np.array(arr, copy=True)).permute(2, 0, 1).float().div_(255.0) - IMAGENET_MEAN) / IMAGENET_STD

        tab_clean = torch.tensor(self.tabular_data[idx], dtype=torch.float32)
        mask_clean = torch.tensor(self.missing_mask[idx], dtype=torch.float32)
        tab_active = tab_clean.clone()
        mask_active = mask_clean.clone()

        if self.is_train and self.modality_dropout_p > 0.0:
            if torch.rand(1).item() < self.modality_dropout_p:
                tab_active = torch.zeros_like(tab_clean)
                mask_active = torch.zeros_like(mask_clean)

        return {
            "image": img_t,
            "tabular": tab_active,
            "mask": mask_active,
            "tabular_clean": tab_clean,
            "mask_clean": mask_clean,
            "has_comorb": torch.tensor(bool(self.has_comorb[idx]), dtype=torch.bool),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class ModelEMAWarmup:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema_model = copy.deepcopy(model)
        self.ema_model.eval()
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        eff_decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, ema_v in self.ema_model.state_dict().items():
            model_v = msd[k].detach()
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(eff_decay).add_(model_v, alpha=1.0 - eff_decay)
            else:
                ema_v.copy_(model_v)


def optimize_class_thresholds(y_true, y_prob):
    best_f1 = f1_score(y_true, np.argmax(y_prob, axis=1), average="macro", zero_division=0)
    best_mult = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    for m1 in np.linspace(0.70, 1.80, 23):
        for m2 in np.linspace(0.70, 1.80, 23):
            mult = np.array([1.0, m1, m2], dtype=np.float32)
            score = f1_score(y_true, np.argmax(y_prob * mult, axis=1), average="macro", zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_mult = mult
    return best_mult, best_f1


def compute_detailed_metrics(y_true, y_prob, y_pred):
    y_oh = label_binarize(y_true, classes=[0, 1, 2])
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    prec, rec, spec = np.zeros(3), np.zeros(3), np.zeros(3)
    for c in range(3):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = cm.sum() - (tp + fp + fn)
        prec[c] = tp / max(tp + fp, 1)
        rec[c] = tp / max(tp + fn, 1)
        spec[c] = tn / max(tn + fp, 1)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "auroc": float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")),
        "auprc": float(average_precision_score(y_oh, y_prob, average="macro")),
        "brier": float(np.mean(np.sum((y_prob - y_oh) ** 2, axis=1))),
        "f1_cls": f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0),
        "prec_cls": prec,
        "rec_cls": rec,
        "spec_cls": spec,
        "auroc_cls": roc_auc_score(y_oh, y_prob, average=None),
        "auprc_cls": average_precision_score(y_oh, y_prob, average=None),
        "cm": cm,
    }


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device, use_amp, desc="Eval", leave=False, detailed_outputs=False):
    model.eval()
    total_loss = 0.0
    all_y, all_probs, all_vis, all_mm = [], [], [], []
    gate_val = None
    pbar = tqdm(loader, desc=desc, leave=leave)
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True) if batch["image"].numel() > 0 else None
        tabular = batch["tabular_clean"].to(device, non_blocking=True)
        masks = batch["mask_clean"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True).long()
        with torch.amp.autocast("cuda", enabled=use_amp):
            if detailed_outputs and hasattr(model, "forward_detailed"):
                logits, vis_l, mm_l, gate = model.forward_detailed(images, tabular, masks)
                if vis_l is not None:
                    all_vis.append(vis_l.float().cpu().numpy())
                    all_mm.append(mm_l.float().cpu().numpy())
                    gate_val = gate.float().cpu().numpy()[0]
            else:
                logits = model(images, tabular, masks)
            loss = criterion(logits, labels)
        b_loss = loss.item()
        total_loss += b_loss
        all_y.append(labels.cpu().numpy())
        all_probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        pbar.set_postfix({"loss": f"{b_loss:.4f}"})

    avg_loss = total_loss / max(len(loader), 1)
    y_true = np.concatenate(all_y, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    y_prob = y_prob / np.maximum(y_prob.sum(axis=1, keepdims=True), 1e-12)
    y_pred = np.argmax(y_prob, axis=1)
    metrics = compute_detailed_metrics(y_true, y_prob, y_pred)
    extras = {
        "vis_logits": np.concatenate(all_vis, axis=0) if all_vis else None,
        "mm_logits": np.concatenate(all_mm, axis=0) if all_mm else None,
        "gate": gate_val,
    }
    return avg_loss, metrics, y_true, y_prob, y_pred, extras


def build_model_and_optimizer(model_type: str, config: dict, device):
    ft_cfg = config["finetuning"]
    bb_lr = float(ft_cfg["backbone_lr"])
    hd_lr = float(ft_cfg["learning_rate"])
    gt_lr = float(ft_cfg.get("gate_lr", 1e-3))
    wd = float(ft_cfg["weight_decay"])
    vis_drop = float(config["fusion"].get("visual_head_dropout", 0.10))
    ssl_ckpt = os.path.join(resolve_project_path(config["ssl_training"]["checkpoint_dir"]), "best_model.pth")

    if model_type == "ssl_v5":
        model = BRSETClassifierV5(config, fusion_mode="full", pretrained_vision=True).to(device)
        model.load_ssl_weights(ssl_ckpt, device)
        param_groups = [
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and "ssl_base" in n], "lr": bb_lr, "weight_decay": wd},
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and "ssl_base" not in n and "multimodal_alpha" not in n], "lr": hd_lr, "weight_decay": wd},
            {"params": [model.multimodal_alpha], "lr": gt_lr, "weight_decay": 0.0},
        ]
    elif model_type == "sup_mm":
        model = BRSETClassifierV5(config, fusion_mode="full", pretrained_vision=True).to(device)
        param_groups = [
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and "ssl_base" in n], "lr": bb_lr, "weight_decay": wd},
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and "ssl_base" not in n and "multimodal_alpha" not in n], "lr": hd_lr, "weight_decay": wd},
            {"params": [model.multimodal_alpha], "lr": gt_lr, "weight_decay": 0.0},
        ]
    elif model_type == "ssl_concat":
        model = BRSETClassifierV5(config, fusion_mode="simple_concat", pretrained_vision=True).to(device)
        model.load_ssl_weights(ssl_ckpt, device)
        param_groups = [
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and "ssl_base" in n], "lr": bb_lr, "weight_decay": wd},
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and "ssl_base" not in n], "lr": hd_lr, "weight_decay": wd},
        ]
    elif model_type in ("weighted_rn50", "vanilla_rn50"):
        model = ImageOnlyResNet50V5(num_classes=3, dropout=vis_drop, pretrained=True).to(device)
        param_groups = [
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n], "lr": bb_lr, "weight_decay": wd},
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n], "lr": hd_lr, "weight_decay": wd},
        ]
    elif model_type == "tab_only":
        model = TabularOnlyFTTransformerV5(config).to(device)
        param_groups = [
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and "tabular_encoder" in n], "lr": bb_lr, "weight_decay": wd},
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and "tabular_encoder" not in n], "lr": hd_lr, "weight_decay": wd},
        ]
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return model, AdamW(param_groups)


def format_summary_row(model_type, seed, eval_mode, label_percent, test_loss, m, best_val_f1, best_val_auroc, gate_vals):
    g_str = ";".join(f"{x:.4f}" for x in gate_vals) if gate_vals is not None else "n/a"
    return {
        "model": model_type, "seed": seed, "eval_mode": eval_mode, "label_percent": label_percent,
        "test_loss": round(test_loss, 6), "test_acc": round(m["acc"], 6),
        "test_macro_f1": round(m["macro_f1"], 6), "test_auroc": round(m["auroc"], 6),
        "test_auprc": round(m["auprc"], 6), "brier_score": round(m["brier"], 6),
        "f1_normal": round(float(m["f1_cls"][0]), 6), "f1_npdr": round(float(m["f1_cls"][1]), 6), "f1_pdr": round(float(m["f1_cls"][2]), 6),
        "prec_normal": round(float(m["prec_cls"][0]), 6), "prec_npdr": round(float(m["prec_cls"][1]), 6), "prec_pdr": round(float(m["prec_cls"][2]), 6),
        "rec_normal": round(float(m["rec_cls"][0]), 6), "rec_npdr": round(float(m["rec_cls"][1]), 6), "rec_pdr": round(float(m["rec_cls"][2]), 6),
        "spec_normal": round(float(m["spec_cls"][0]), 6), "spec_npdr": round(float(m["spec_cls"][1]), 6), "spec_pdr": round(float(m["spec_cls"][2]), 6),
        "auroc_normal": round(float(m["auroc_cls"][0]), 6), "auroc_npdr": round(float(m["auroc_cls"][1]), 6), "auroc_pdr": round(float(m["auroc_cls"][2]), 6),
        "auprc_normal": round(float(m["auprc_cls"][0]), 6), "auprc_npdr": round(float(m["auprc_cls"][1]), 6), "auprc_pdr": round(float(m["auprc_cls"][2]), 6),
        "best_val_f1": round(best_val_f1, 6), "best_val_auroc": round(best_val_auroc, 6), "gate_tanh_alpha": g_str,
    }


def main():
    parser = argparse.ArgumentParser(description="Turbo Cached V5 Experiment Trainer")
    parser.add_argument("--model_type", type=str, required=True, choices=VALID_MODELS)
    parser.add_argument("--label_percent", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    with open(os.path.join(CURRENT_DIR, "config_v5.yaml"), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    pct = float(args.label_percent)
    pct_str = str(int(pct)) if pct.is_integer() else str(pct)
    seed = int(args.seed)
    model_type = args.model_type

    save_root = resolve_project_path(config["finetuning"]["save_dir"])
    run_dir = os.path.join(save_root, model_type, f"percent_{pct_str}")
    os.makedirs(run_dir, exist_ok=True)

    ckpt_path = os.path.join(run_dir, f"best_{model_type}_p{pct_str}_seed_{seed}.pth")
    hist_path = os.path.join(run_dir, f"history_{model_type}_p{pct_str}_seed_{seed}.csv")
    sum_path = os.path.join(run_dir, f"summary_{model_type}_p{pct_str}_seed_{seed}.csv")
    pred_path = os.path.join(run_dir, f"predictions_{model_type}_p{pct_str}_seed_{seed}.npz")
    rep_path = os.path.join(run_dir, f"report_{model_type}_p{pct_str}_seed_{seed}.txt")

    if (not args.force) and os.path.exists(sum_path) and os.path.exists(pred_path) and os.path.exists(ckpt_path):
        print(f"⏭️ Skipping {model_type} | {pct_str}% | Seed {seed} (already completed)")
        return

    set_seed(seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ft_cfg = config["finetuning"]
    ds_cfg = config["dataset"]
    img_size = int(ds_cfg["finetune_image_size"])
    batch_size = int(ft_cfg["batch_size"])
    eval_bs = int(ft_cfg.get("eval_batch_size", 64))
    grad_accum = int(ft_cfg["grad_accum_steps"])
    num_workers = int(ft_cfg["num_workers"])
    num_epochs = int(ft_cfg["epochs"])
    patience = int(ft_cfg["early_stopping_patience"])
    grad_clip = float(ft_cfg["grad_clip_norm"])
    ema_decay = float(ft_cfg["ema_decay"])
    min_samples = int(ft_cfg.get("min_samples_per_class", 20))
    use_amp = bool(ft_cfg["mixed_precision"]) and (device.type == "cuda")

    skip_images = (model_type == "tab_only")
    mod_drop_p = float(config["fusion"]["modality_dropout_p"]) if model_type in ("ssl_v5", "sup_mm", "ssl_concat") else 0.0
    weight_power = 0.0 if model_type == "vanilla_rn50" else float(ft_cfg["class_weight_power"])

    print(f"🚀 V5 Turbo Training | Model: {model_type} | Labels: {pct_str}% | Seed: {seed} | Device: {device}")

    csv_path = resolve_project_path(ds_cfg["csv_path"])
    img_dir = resolve_project_path(ds_cfg["img_dir"])
    cache_npy = resolve_project_path(ds_cfg.get("image_cache_npy", "data/processed/brset_224_uint8.npy"))

    full_df = verify_and_load_master_split_v5(csv_path)
    scaler_tab = fit_train_only_scaler_v5(full_df)
    img_mmap = None if skip_images else build_or_open_image_cache(full_df, img_dir, cache_npy, img_size=img_size)

    train_global_all = full_df.index[full_df["split"] == "train"].to_numpy()
    val_global_idx = full_df.index[full_df["split"] == "val"].to_numpy()
    test_global_idx = full_df.index[full_df["split"] == "test"].to_numpy()

    train_full_df = full_df.iloc[train_global_all].reset_index(drop=True)
    val_df = full_df.iloc[val_global_idx].reset_index(drop=True)
    test_df = full_df.iloc[test_global_idx].reset_index(drop=True)

    _, _, train_full_labels, _ = parse_clinical_dataframe_v5(train_full_df)
    active_local_idx = subset_train_indices_v5(train_full_labels, percent=pct, min_samples=min_samples, random_state=seed)
    train_df = train_full_df.iloc[active_local_idx].reset_index(drop=True)
    train_global_idx = train_global_all[active_local_idx]

    train_ds = FastMmapBRSETDatasetV5(train_df, train_global_idx, img_mmap, scaler_tab, is_train=True, modality_dropout_p=mod_drop_p, skip_images=skip_images)
    val_ds = FastMmapBRSETDatasetV5(val_df, val_global_idx, img_mmap, scaler_tab, is_train=False, modality_dropout_p=0.0, skip_images=skip_images)
    test_ds = FastMmapBRSETDatasetV5(test_df, test_global_idx, img_mmap, scaler_tab, is_train=False, modality_dropout_p=0.0, skip_images=skip_images)

    class_counts = np.bincount(train_ds.labels, minlength=3)
    if weight_power > 0.0:
        raw_w = len(train_ds) / (3.0 * np.maximum(class_counts, 1))
        class_weights = torch.tensor(np.power(raw_w, weight_power), dtype=torch.float32, device=device)
    else:
        class_weights = torch.ones(3, dtype=torch.float32, device=device)

    print(f"📊 Train:{len(train_ds)} | Val:{len(val_ds)} | Test:{len(test_ds)} | Counts:{class_counts.tolist()} | Weights:{[round(x,3) for x in class_weights.tolist()]}")

    w_tr = 0 if skip_images else num_workers
    w_ev = 0 if skip_images else min(2, num_workers)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=w_tr, pin_memory=use_amp, drop_last=(len(train_ds) >= batch_size), persistent_workers=(w_tr > 0))
    val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False, num_workers=w_ev, pin_memory=use_amp, persistent_workers=(w_ev > 0))
    test_loader = DataLoader(test_ds, batch_size=eval_bs, shuffle=False, num_workers=w_ev, pin_memory=use_amp, persistent_workers=(w_ev > 0))

    model, optimizer = build_model_and_optimizer(model_type, config, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema_helper = ModelEMAWarmup(model, decay=ema_decay)

    with open(hist_path, "w", encoding="utf-8") as f:
        f.write("epoch,lr_bb,lr_hd,train_loss,train_macro_f1,val_loss,val_acc,val_macro_f1,val_auroc,val_auprc,composite_score,val_f1_n,val_f1_np,val_f1_p,is_best\n")

    best_score, best_val_f1, best_val_auroc, no_improve = -float("inf"), 0.0, 0.0, 0

    for epoch in range(num_epochs):
        model.train()
        tr_loss = 0.0
        tr_preds, tr_targets = [], []
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"{model_type} {pct_str}% s{seed} Ep {epoch+1:02d}/{num_epochs} [Train]", leave=False)
        for step, batch in enumerate(pbar):
            images = batch["image"].to(device, non_blocking=True) if batch["image"].numel() > 0 else None
            tabular = batch["tabular"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True).long()

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images, tabular, masks)
                loss = criterion(logits, labels) / grad_accum

            grad_scaler.scale(loss).backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                grad_scaler.step(optimizer)
                grad_scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema_helper.update(model)

            b_loss = loss.item() * grad_accum
            tr_loss += b_loss
            tr_preds.append(torch.argmax(logits.detach(), dim=1).cpu().numpy())
            tr_targets.append(labels.detach().cpu().numpy())
            pbar.set_postfix({"loss": f"{b_loss:.4f}"})

        lr_bb, lr_hd = optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"]
        scheduler.step()
        avg_tr = tr_loss / max(len(train_loader), 1)
        tr_f1 = float(f1_score(np.concatenate(tr_targets), np.concatenate(tr_preds), average="macro", zero_division=0))

        vloss_raw, m_raw, _, _, _, _ = evaluate_loader(model, val_loader, criterion, device, use_amp, desc=f"{model_type} {pct_str}% s{seed} Ep {epoch+1:02d} [Val-RAW]")
        vloss_ema, m_ema, _, _, _, _ = evaluate_loader(ema_helper.ema_model, val_loader, criterion, device, use_amp, desc=f"{model_type} {pct_str}% s{seed} Ep {epoch+1:02d} [Val-EMA]")

        score_raw = 0.40 * m_raw["macro_f1"] + 0.30 * m_raw["auroc"] + 0.30 * m_raw["auprc"] - 0.10 * vloss_raw
        score_ema = 0.40 * m_ema["macro_f1"] + 0.30 * m_ema["auroc"] + 0.30 * m_ema["auprc"] - 0.10 * vloss_ema

        if score_ema >= score_raw:
            avg_vl, mv, comp_score, sd, src_tag = vloss_ema, m_ema, score_ema, ema_helper.ema_model.state_dict(), "EMA"
        else:
            avg_vl, mv, comp_score, sd, src_tag = vloss_raw, m_raw, score_raw, model.state_dict(), "RAW"

        is_best = comp_score > best_score
        if is_best:
            best_score, best_val_f1, best_val_auroc, no_improve = comp_score, mv["macro_f1"], mv["auroc"], 0
            torch.save(sd, ckpt_path)
            tag = f" 🌟 [Best ({src_tag}) F1:{mv['macro_f1']:.4f}, AUC:{mv['auroc']:.4f}, AP:{mv['auprc']:.4f}]"
        else:
            no_improve += 1
            tag = f" ⚠️ [NoImp: {no_improve}/{patience}]"

        with open(hist_path, "a", encoding="utf-8") as f:
            f.write(f"{epoch+1},{lr_bb:.6e},{lr_hd:.6e},{avg_tr:.4f},{tr_f1:.4f},{avg_vl:.4f},{mv['acc']:.4f},{mv['macro_f1']:.4f},{mv['auroc']:.4f},{mv['auprc']:.4f},{comp_score:.4f},{mv['f1_cls'][0]:.4f},{mv['f1_cls'][1]:.4f},{mv['f1_cls'][2]:.4f},{int(is_best)}\n")

        gate_txt = ""
        if hasattr(model, "multimodal_alpha"):
            gv = torch.tanh(model.multimodal_alpha).detach().cpu().numpy()[0]
            gate_txt = " | Gate:[" + ", ".join(f"{x:+.3f}" for x in gv) + "]"

        print(f"Ep {epoch+1:02d}/{num_epochs} | Tr:{avg_tr:.4f} (F1:{tr_f1:.4f}) | Val:{avg_vl:.4f} | Val F1:{mv['macro_f1']:.4f} (N:{mv['f1_cls'][0]:.2f}, NP:{mv['f1_cls'][1]:.2f}, P:{mv['f1_cls'][2]:.2f}) | AUC:{mv['auroc']:.4f} | AP:{mv['auprc']:.4f}{gate_txt}{tag}")

        if no_improve >= patience:
            print(f"🛑 Early stopping at epoch {epoch+1}.")
            break

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    _, _, y_true_val, y_prob_val, _, _ = evaluate_loader(model, val_loader, criterion, device, use_amp, desc=f"{model_type} {pct_str}% s{seed} [Val-Calib]")
    best_mult, val_f1_cal = optimize_class_thresholds(y_true_val, y_prob_val)

    test_loss, m_std, y_true_t, y_prob_t, y_pred_std, extras = evaluate_loader(
        model, test_loader, criterion, device, use_amp, desc=f"{model_type} {pct_str}% s{seed} [Testing]", leave=True, detailed_outputs=True
    )
    y_pred_cal = np.argmax(y_prob_t * best_mult, axis=1)
    m_cal = compute_detailed_metrics(y_true_t, y_prob_t, y_pred_cal)

    pd.DataFrame([
        format_summary_row(model_type, seed, "Standard_Argmax", pct, test_loss, m_std, best_val_f1, best_val_auroc, extras["gate"]),
        format_summary_row(model_type, seed, "Calibrated_Threshold", pct, test_loss, m_cal, val_f1_cal, best_val_auroc, extras["gate"]),
    ]).to_csv(sum_path, index=False)

    npz_payload = {
        "y_true": y_true_t, "y_prob": y_prob_t, "y_pred_std": y_pred_std, "y_pred_cal": y_pred_cal,
        "best_mult": best_mult, "patient_ids": test_ds.patient_ids,
        "diabetes_flag": test_ds.raw_tabular[:, 2], "has_comorb": test_ds.has_comorb,
    }
    if extras["vis_logits"] is not None:
        npz_payload["vis_logits"] = extras["vis_logits"]
        npz_payload["mm_logits"] = extras["mm_logits"]
        npz_payload["gate"] = extras["gate"]
    np.savez_compressed(pred_path, **npz_payload)

    gate_rep = "[" + ", ".join(f"{x:+.4f}" for x in extras["gate"]) + "]" if extras["gate"] is not None else "N/A"
    mult_rep = "[" + ", ".join(f"{x:.2f}" for x in best_mult) + "]"
    report = (
        f"============================================================\n"
        f"V5 MATCHED PROTOCOL | {model_type} | {pct_str}% LABELS | SEED {seed}\n"
        f"============================================================\n"
        f"Test AUROC: {m_std['auroc']:.4f} | Macro-AUPRC: {m_std['auprc']:.4f} | Brier: {m_std['brier']:.4f}\n"
        f"Standard Argmax  -> Macro-F1: {m_std['macro_f1']:.4f} | Acc: {m_std['acc']:.4f} | "
        f"F1 (N/NP/P): {m_std['f1_cls'][0]:.4f} / {m_std['f1_cls'][1]:.4f} / {m_std['f1_cls'][2]:.4f}\n"
        f"Calibrated ({mult_rep}) -> Macro-F1: {m_cal['macro_f1']:.4f} | Acc: {m_cal['acc']:.4f}\n"
        f"Per-Class AUPRC  -> N:{m_std['auprc_cls'][0]:.4f}, NP:{m_std['auprc_cls'][1]:.4f}, P:{m_std['auprc_cls'][2]:.4f}\n"
        f"Learned Gate     -> {gate_rep}\n\n"
        f"{classification_report(y_true_t, y_pred_std, target_names=CLASS_NAMES, digits=4, zero_division=0)}\n"
        f"Confusion Matrix (Standard):\n{m_std['cm']}\n"
    )
    print(report)
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    main()