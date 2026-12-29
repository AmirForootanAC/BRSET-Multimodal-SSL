import os
import sys
import math
import random
import yaml
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import GradScaler, autocast
from torchvision import transforms
from tqdm import tqdm

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
sys.path.insert(0, CURRENT_DIR)

from dataset_v5 import (
    verify_and_load_master_split_v5,
    fit_train_only_scaler_v5,
    parse_clinical_dataframe_v5,
    detect_image_column,
)
from models_v5 import BRSETMultimodalSSLV5


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def off_diagonal(x: torch.Tensor) -> torch.Tensor:
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def resolve_project_path(rel_path: str) -> str:
    return rel_path if os.path.isabs(rel_path) else os.path.join(PROJECT_ROOT, rel_path)


def build_or_open_image_cache(full_df: pd.DataFrame, img_dir: str, cache_npy: str, img_size: int = 224) -> np.ndarray:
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


class FastMmapSSLDatasetV5(Dataset):
    """Zero-JPEG-I/O dual-view SSL dataset backed by pre-resized memory-mapped uint8 array."""

    def __init__(
        self,
        sub_df: pd.DataFrame,
        global_indices: np.ndarray,
        img_mmap: np.ndarray,
        scaler,
        query_transform,
        key_transform,
        is_train: bool = True,
        modality_dropout_p: float = 0.20,
    ):
        self.sub_df = sub_df.reset_index(drop=True)
        self.global_indices = np.asarray(global_indices, dtype=np.int64)
        self.img_mmap = img_mmap
        self.query_transform = query_transform
        self.key_transform = key_transform
        self.is_train = bool(is_train)
        self.modality_dropout_p = float(modality_dropout_p)

        self.raw_tabular, self.missing_mask, _, self.has_comorb = parse_clinical_dataframe_v5(self.sub_df)
        self.tabular_data = scaler.transform(self.raw_tabular, self.missing_mask)

    def __len__(self):
        return len(self.sub_df)

    def __getitem__(self, idx: int):
        arr = self.img_mmap[self.global_indices[idx]]
        pil_img = Image.fromarray(arr)
        img_q = self.query_transform(pil_img)
        img_k = self.key_transform(pil_img)

        tab_clean = torch.tensor(self.tabular_data[idx], dtype=torch.float32)
        mask_clean = torch.tensor(self.missing_mask[idx], dtype=torch.float32)
        tab_active = tab_clean.clone()
        mask_active = mask_clean.clone()

        if self.is_train and self.modality_dropout_p > 0.0:
            obs_idx = torch.nonzero(mask_clean > 0.5, as_tuple=False).flatten()
            if len(obs_idx) > 1:
                keep = (torch.rand(len(obs_idx)) > self.modality_dropout_p).float()
                if keep.sum() == 0:
                    keep[torch.randint(0, len(obs_idx), (1,)).item()] = 1.0
                drop_mask = torch.zeros_like(mask_clean)
                drop_mask[obs_idx] = keep
                tab_active = tab_clean * drop_mask
                mask_active = mask_clean * drop_mask

        return {
            "image": img_q,
            "image_key": img_k,
            "tabular": tab_active,
            "mask": mask_active,
            "tabular_clean": tab_clean,
            "mask_clean": mask_clean,
            "has_comorb": torch.tensor(bool(self.has_comorb[idx]), dtype=torch.bool),
        }


class HybridMoCoVICRegEngineV5(nn.Module):
    def __init__(
        self,
        embed_dim: int = 256,
        img_queue_size: int = 2048,
        obs_queue_size: int = 1024,
        temperature: float = 0.07,
        fn_sim_threshold: float = 0.95,
        intra_w: float = 0.65,
        cross_w: float = 0.35,
    ):
        super().__init__()
        self.img_queue_size = img_queue_size
        self.obs_queue_size = obs_queue_size
        self.embed_dim = embed_dim
        self.temperature = temperature
        self.fn_sim_threshold = fn_sim_threshold
        self.intra_w = intra_w
        self.cross_w = cross_w

        self.register_buffer("img_queue", F.normalize(torch.randn(embed_dim, img_queue_size), dim=0, eps=1e-6))
        self.register_buffer("img_ptr", torch.zeros(1, dtype=torch.long))

        self.register_buffer("obs_img_queue", F.normalize(torch.randn(embed_dim, obs_queue_size), dim=0, eps=1e-6))
        self.register_buffer("obs_tab_queue", F.normalize(torch.randn(embed_dim, obs_queue_size), dim=0, eps=1e-6))
        self.register_buffer("obs_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def update_momentum_encoder(self, query_model, key_model, m: float = 0.996):
        for pq, pk in zip(query_model.parameters(), key_model.parameters()):
            if torch.isfinite(pq.data).all():
                pk.data.mul_(m).add_(pq.detach().data, alpha=1.0 - m)

    @torch.no_grad()
    def _enqueue_ring(self, queue: torch.Tensor, ptr_buf: torch.Tensor, keys: torch.Tensor):
        n = keys.size(0)
        if n == 0:
            return
        qsize = queue.size(1)
        if n >= qsize:
            queue.copy_(keys[-qsize:].T)
            ptr_buf[0] = 0
            return
        ptr = int(ptr_buf.item())
        if ptr + n <= qsize:
            queue[:, ptr:ptr + n] = keys.T
        else:
            rem = qsize - ptr
            queue[:, ptr:] = keys[:rem].T
            queue[:, :n - rem] = keys[rem:].T
        ptr_buf[0] = (ptr + n) % qsize

    @torch.no_grad()
    def enqueue_dequeue(self, key_img_emb: torch.Tensor, key_tab_emb: torch.Tensor, has_comorb: torch.Tensor):
        if not (torch.isfinite(key_img_emb).all() and torch.isfinite(key_tab_emb).all()):
            return
        img_n = F.normalize(key_img_emb.detach().float(), dim=1, eps=1e-6)
        tab_n = F.normalize(key_tab_emb.detach().float(), dim=1, eps=1e-6)
        self._enqueue_ring(self.img_queue, self.img_ptr, img_n)

        if has_comorb.any():
            self._enqueue_ring(self.obs_img_queue, self.obs_ptr, img_n[has_comorb])
            obs_n = int(has_comorb.sum().item())
            ptr_prev = (int(self.obs_ptr.item()) - obs_n) % self.obs_queue_size
            tmp_ptr = torch.tensor([ptr_prev], dtype=torch.long, device=self.obs_ptr.device)
            self._enqueue_ring(self.obs_tab_queue, tmp_ptr, tab_n[has_comorb])

    def compute_vicreg_var_cov_loss(self, z_img: torch.Tensor, z_tab: torch.Tensor) -> torch.Tensor:
        bs, d = z_img.shape
        target_std = 1.0 / math.sqrt(d)

        std_img = torch.sqrt(z_img.var(dim=0, unbiased=False) + 1e-4)
        var_img = torch.mean(F.relu(target_std - std_img)) / target_std
        z_img_c = z_img - z_img.mean(dim=0, keepdim=True)
        cov_img = (z_img_c.T @ z_img_c) / max(bs - 1, 1)
        cov_loss_img = off_diagonal(cov_img).pow(2).sum()

        if z_tab is not None and z_tab.size(0) >= 4:
            std_tab = torch.sqrt(z_tab.var(dim=0, unbiased=False) + 1e-4)
            var_tab = torch.mean(F.relu(target_std - std_tab)) / target_std
            z_tab_c = z_tab - z_tab.mean(dim=0, keepdim=True)
            cov_tab = (z_tab_c.T @ z_tab_c) / max(z_tab.size(0) - 1, 1)
            cov_loss_tab = off_diagonal(cov_tab).pow(2).sum()
            return 0.5 * (var_img + var_tab) + (cov_loss_img + cov_loss_tab)
        return var_img + cov_loss_img

    def compute_hybrid_loss(self, q_img, q_tab, k_img, k_tab, has_comorb, vicreg_weight: float = 0.15):
        qi = F.normalize(q_img.float(), dim=1, eps=1e-6)
        qt = F.normalize(q_tab.float(), dim=1, eps=1e-6)
        ki = F.normalize(k_img.detach().float(), dim=1, eps=1e-6)
        kt = F.normalize(k_tab.detach().float(), dim=1, eps=1e-6)

        B = qi.size(0)
        targets_all = torch.arange(B, dtype=torch.long, device=qi.device)

        logits_i2i = torch.cat([
            (qi @ ki.T) / self.temperature,
            (qi @ self.img_queue.clone().detach()) / self.temperature,
        ], dim=1)
        loss_intra = F.cross_entropy(logits_i2i, targets_all)

        if has_comorb.sum() >= 2:
            qi_o, qt_o, ki_o, kt_o = qi[has_comorb], qt[has_comorb], ki[has_comorb], kt[has_comorb]
            n_o = qi_o.size(0)
            targets_o = torch.arange(n_o, dtype=torch.long, device=qi.device)

            obs_tab_q = self.obs_tab_queue.clone().detach()
            obs_img_q = self.obs_img_queue.clone().detach()

            fn_q = (kt_o @ obs_tab_q) > self.fn_sim_threshold
            fn_b = ((kt_o @ kt_o.T) > self.fn_sim_threshold) & (~torch.eye(n_o, dtype=torch.bool, device=qi.device))

            l_i2t = torch.cat([
                ((qi_o @ kt_o.T) / self.temperature).masked_fill(fn_b, -1e4),
                ((qi_o @ obs_tab_q) / self.temperature).masked_fill(fn_q, -1e4),
            ], dim=1)
            l_t2i = torch.cat([
                ((qt_o @ ki_o.T) / self.temperature).masked_fill(fn_b, -1e4),
                ((qt_o @ obs_img_q) / self.temperature).masked_fill(fn_q, -1e4),
            ], dim=1)
            loss_cross = 0.5 * (F.cross_entropy(l_i2t, targets_o) + F.cross_entropy(l_t2i, targets_o))
            moco_loss = self.intra_w * loss_intra + self.cross_w * loss_cross
            vicreg_loss = self.compute_vicreg_var_cov_loss(qi, qt_o)
        else:
            loss_cross = torch.tensor(0.0, device=qi.device)
            moco_loss = loss_intra
            vicreg_loss = self.compute_vicreg_var_cov_loss(qi, None)

        total_loss = moco_loss + vicreg_weight * vicreg_loss
        return total_loss, moco_loss, loss_intra, loss_cross, vicreg_loss


@torch.no_grad()
def compute_effective_rank(emb_matrix: torch.Tensor) -> float:
    z = emb_matrix.float()
    z = z - z.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(z)
    p = sv / (sv.sum() + 1e-12)
    return float(torch.exp(-(p * torch.log(p + 1e-12)).sum()).item())


@torch.no_grad()
def evaluate_ssl_validation(model, key_model, val_loader, ssl_engine, device, vicreg_w: float = 0.15):
    model.eval()
    key_model.eval()
    tot_l, moco_l, vic_l, steps = 0.0, 0.0, 0.0, 0
    all_qi, all_qt = [], []

    for batch in tqdm(val_loader, desc="SSL V5 [Val]", leave=False):
        img_q = batch["image"].to(device, non_blocking=True)
        img_k = batch["image_key"].to(device, non_blocking=True)
        tab_c = batch["tabular_clean"].to(device, non_blocking=True)
        msk_c = batch["mask_clean"].to(device, non_blocking=True)
        has_c = batch["has_comorb"].to(device, non_blocking=True)

        with autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            q_img, q_tab = model(img_q, tab_c, msk_c)
            k_img, k_tab = key_model(img_k, tab_c, msk_c)

        loss, m_l, _, _, v_l = ssl_engine.compute_hybrid_loss(q_img, q_tab, k_img, k_tab, has_c, vicreg_weight=vicreg_w)
        if torch.isfinite(loss):
            tot_l += loss.item()
            moco_l += m_l.item()
            vic_l += v_l.item()
            steps += 1
            all_qi.append(q_img.float().cpu())
            if has_c.any():
                all_qt.append(q_tab[has_c].float().cpu())

    d = max(steps, 1)
    qi_m = torch.cat(all_qi, dim=0)
    qt_m = torch.cat(all_qt, dim=0)
    return (
        tot_l / d,
        moco_l / d,
        vic_l / d,
        float(qi_m.std(dim=0).mean().item()),
        float(qt_m.std(dim=0).mean().item()),
        compute_effective_rank(qi_m),
        compute_effective_rank(qt_m),
    )


def set_vision_backbone_trainable(model: BRSETMultimodalSSLV5, trainable: bool):
    for p in model.vision_encoder.backbone.parameters():
        p.requires_grad = trainable


def main():
    with open(os.path.join(CURRENT_DIR, "config_v5.yaml"), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    ssl_cfg = config["ssl_training"]
    ds_cfg = config["dataset"]
    model_cfg = config["model"]
    fusion_cfg = config["fusion"]

    set_seed(int(ssl_cfg["seed"]))
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    img_size = int(ds_cfg["ssl_image_size"])
    batch_size = int(ssl_cfg["batch_size"])
    eval_bs = int(ssl_cfg.get("eval_batch_size", 64))
    grad_accum = int(ssl_cfg["grad_accum_steps"])
    num_epochs = int(ssl_cfg["epochs"])
    freeze_bb_epochs = int(ssl_cfg.get("freeze_backbone_epochs", 3))
    warmup_epochs = int(ssl_cfg.get("warmup_queue_epochs", 3))
    patience = int(ssl_cfg["early_stopping_patience"])
    moco_m = float(ssl_cfg["moco_momentum"])
    vicreg_w = float(ssl_cfg["vicreg_weight"])
    bb_lr = float(ssl_cfg["backbone_lr"])
    hd_lr = float(ssl_cfg["head_lr"])
    wd = float(ssl_cfg["weight_decay"])
    grad_clip = float(ssl_cfg["grad_clip_norm"])
    save_every = int(ssl_cfg["save_every_n_epochs"])
    num_workers = int(ssl_cfg["num_workers"])

    csv_path = resolve_project_path(ds_cfg["csv_path"])
    img_dir = resolve_project_path(ds_cfg["img_dir"])
    cache_npy = resolve_project_path(ds_cfg.get("image_cache_npy", "data/processed/brset_224_uint8.npy"))
    ckpt_dir = resolve_project_path(ssl_cfg["checkpoint_dir"])
    os.makedirs(ckpt_dir, exist_ok=True)

    full_df = verify_and_load_master_split_v5(csv_path)
    scaler_tab = fit_train_only_scaler_v5(full_df)
    scaler_tab.save(os.path.join(ckpt_dir, "scaler_stats_v5.json"))
    img_mmap = build_or_open_image_cache(full_df, img_dir, cache_npy, img_size=img_size)

    train_global_idx = full_df.index[full_df["split"] == "train"].to_numpy()
    val_global_idx = full_df.index[full_df["split"] == "val"].to_numpy()
    test_global_idx = full_df.index[full_df["split"] == "test"].to_numpy()

    train_df = full_df.iloc[train_global_idx].reset_index(drop=True)
    val_df = full_df.iloc[val_global_idx].reset_index(drop=True)
    test_df = full_df.iloc[test_global_idx].reset_index(drop=True)

    print("🚀 Starting Multimodal SSL V5 Turbo (Cached Mmap + Collision-Free MoCo-v2 + VICReg)")
    print(f"🔒 Train:{len(train_df)} ({train_df['patient_id'].nunique()} pats) | "
          f"Val:{len(val_df)} ({val_df['patient_id'].nunique()} pats) | "
          f"Test Locked:{len(test_df)} ({test_df['patient_id'].nunique()} pats)")

    ssl_aug = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.65, 1.0), ratio=(0.90, 1.10)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.10, hue=0.02),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_clean_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = FastMmapSSLDatasetV5(
        train_df, train_global_idx, img_mmap, scaler_tab,
        query_transform=ssl_aug, key_transform=ssl_aug,
        is_train=True, modality_dropout_p=float(fusion_cfg["modality_dropout_p"]),
    )
    val_ds = FastMmapSSLDatasetV5(
        val_df, val_global_idx, img_mmap, scaler_tab,
        query_transform=val_clean_tf, key_transform=ssl_aug,
        is_train=False, modality_dropout_p=0.0,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), drop_last=True, persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=eval_bs, shuffle=False, num_workers=min(2, num_workers),
        pin_memory=(device.type == "cuda"), drop_last=True, persistent_workers=(num_workers > 0),
    )

    m_kwargs = dict(
        embed_dim=int(model_cfg["embed_dim"]),
        num_tabular_features=int(ds_cfg["num_tabular_features"]),
        token_dim=int(model_cfg["token_dim"]),
        tab_num_layers=int(model_cfg["tab_num_layers"]),
        tab_nhead=int(model_cfg["tab_nhead"]),
        pretrained_vision=True,
    )
    model = BRSETMultimodalSSLV5(**m_kwargs).to(device)
    key_model = BRSETMultimodalSSLV5(**m_kwargs).to(device)
    key_model.load_state_dict(model.state_dict())
    for p in key_model.parameters():
        p.requires_grad = False

    ssl_engine = HybridMoCoVICRegEngineV5(
        embed_dim=int(model_cfg["embed_dim"]),
        img_queue_size=int(ssl_cfg["img_queue_size"]),
        obs_queue_size=int(ssl_cfg["obs_queue_size"]),
        temperature=float(model_cfg["temperature"]),
        fn_sim_threshold=float(ssl_cfg["fn_sim_threshold"]),
        intra_w=float(ssl_cfg["intra_img_weight"]),
        cross_w=float(ssl_cfg["cross_modal_weight"]),
    ).to(device)

    bb_params = list(model.vision_encoder.backbone.parameters())
    hd_params = list(model.vision_encoder.projection_head.parameters()) + list(model.tabular_encoder.parameters())
    optimizer = AdamW([
        {"params": bb_params, "lr": bb_lr, "weight_decay": wd},
        {"params": hd_params, "lr": hd_lr, "weight_decay": wd},
    ])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    hist_file = os.path.join(ckpt_dir, "ssl_v5_history.csv")
    latest_path = os.path.join(ckpt_dir, "latest_checkpoint.pth")
    best_path = os.path.join(ckpt_dir, "best_model.pth")

    start_epoch = 0
    best_val_loss = float("inf")
    no_improve = 0

    if ssl_cfg.get("resume_from_checkpoint", True) and os.path.exists(latest_path):
        ckpt = torch.load(latest_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        key_model.load_state_dict(ckpt["key_model_state_dict"])
        ssl_engine.load_state_dict(ckpt["ssl_engine_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt["best_val_loss"]
        no_improve = ckpt["no_improve"]
        print(f"🔄 Resumed SSL V5 from Epoch {start_epoch} (Best Val: {best_val_loss:.4f})")
    else:
        with open(hist_file, "w", encoding="utf-8") as f:
            f.write("epoch,lr_bb,lr_hd,train_loss,train_intra,train_cross,train_vicreg,val_loss,val_moco,val_vicreg,val_img_std,val_tab_std,val_img_erank,val_tab_erank,is_best,no_improve\n")

    for epoch in range(start_epoch, num_epochs):
        if epoch < freeze_bb_epochs:
            set_vision_backbone_trainable(model, False)
        elif epoch == freeze_bb_epochs:
            set_vision_backbone_trainable(model, True)
            print(f"🔓 Epoch {epoch+1}: Unfreezing ResNet-50 backbone at gentle LR={bb_lr:.1e}")

        model.train()
        key_model.train()
        tot_s, intra_s, cross_s, vic_s, vsteps = 0.0, 0.0, 0.0, 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"SSL V5 Ep {epoch+1:02d}/{num_epochs} [Train]", leave=False)
        for step, batch in enumerate(pbar):
            img_q = batch["image"].to(device, non_blocking=True)
            img_k = batch["image_key"].to(device, non_blocking=True)
            tab_q = batch["tabular"].to(device, non_blocking=True)
            msk_q = batch["mask"].to(device, non_blocking=True)
            tab_k = batch["tabular_clean"].to(device, non_blocking=True)
            msk_k = batch["mask_clean"].to(device, non_blocking=True)
            has_c = batch["has_comorb"].to(device, non_blocking=True)

            with autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                q_img, q_tab = model(img_q, tab_q, msk_q)
                with torch.no_grad():
                    k_img, k_tab = key_model(img_k, tab_k, msk_k)

            loss, m_l, i_l, c_l, v_l = ssl_engine.compute_hybrid_loss(q_img, q_tab, k_img, k_tab, has_c, vicreg_weight=vicreg_w)
            if torch.isfinite(loss):
                scaler.scale(loss / grad_accum).backward()
                ssl_engine.enqueue_dequeue(k_img, k_tab, has_c)
                tot_s += loss.item()
                intra_s += i_l.item()
                cross_s += c_l.item()
                vic_s += v_l.item()
                vsteps += 1

            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ssl_engine.update_momentum_encoder(model, key_model, m=moco_m)

            if vsteps > 0:
                pbar.set_postfix({"loss": f"{tot_s/vsteps:.3f}", "i2i": f"{intra_s/vsteps:.3f}", "x": f"{cross_s/vsteps:.3f}"})

        lr_b, lr_h = optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"]
        scheduler.step()

        d = max(vsteps, 1)
        tr_l, tr_i, tr_c, tr_v = tot_s / d, intra_s / d, cross_s / d, vic_s / d
        val_l, val_m, val_v, istd, tstd, ier, ter = evaluate_ssl_validation(model, key_model, val_loader, ssl_engine, device, vicreg_w)

        is_best = False
        if (epoch + 1) <= warmup_epochs:
            no_improve = 0
            tag = f" ⏳ [Warmup/Freeze {epoch+1}/{warmup_epochs}]"
            if (epoch + 1) == warmup_epochs:
                best_val_loss = val_l
                is_best = True
                tag = " 🌟 [Baseline Best Set]"
        else:
            if val_l < best_val_loss:
                best_val_loss = val_l
                no_improve = 0
                is_best = True
                tag = f" 🌟 [Best Val: {best_val_loss:.4f}]"
            else:
                no_improve += 1
                tag = f" ⚠️ [NoImp: {no_improve}/{patience}]"

        with open(hist_file, "a", encoding="utf-8") as f:
            f.write(f"{epoch+1},{lr_b:.6e},{lr_h:.6e},{tr_l:.4f},{tr_i:.4f},{tr_c:.4f},{tr_v:.4f},{val_l:.4f},{val_m:.4f},{val_v:.4f},{istd:.5f},{tstd:.5f},{ier:.2f},{ter:.2f},{int(is_best)},{no_improve}\n")

        print(f"🏁 Ep {epoch+1:02d}/{num_epochs} | Tr:{tr_l:.4f} (I2I:{tr_i:.3f}, X:{tr_c:.3f}, VIC:{tr_v:.3f}) | Val:{val_l:.4f} | eRank:{ier:.1f}/{ter:.1f}{tag}")

        if (epoch + 1) % save_every == 0 or is_best:
            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "key_model_state_dict": key_model.state_dict(),
                "ssl_engine_state_dict": ssl_engine.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_loss": best_val_loss,
                "no_improve": no_improve,
                "config": config,
            }
            torch.save(state, latest_path)
            if is_best:
                torch.save(state, best_path)

        if no_improve >= patience:
            print(f"🛑 Early stopping at Epoch {epoch+1}.")
            break


if __name__ == "__main__":
    main()