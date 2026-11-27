import os
import sys
import math
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import GradScaler, autocast
from tqdm import tqdm
import pandas as pd
from sklearn.model_selection import train_test_split

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(SRC_DIR)
sys.path.append(SRC_DIR)

from models.multimodal import BRSETMultimodalSSL
from dataset import BRSETMultimodalDataset
from torchvision import transforms


def off_diagonal(x):
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def apply_gpu_key_augmentation(images):
    """
    Fast, artifact-free GPU augmentation for Momentum Key Encoder.
    """
    B, C, H, W = images.shape
    aug_imgs = images.clone()

    if torch.rand(1).item() < 0.5:
        aug_imgs = torch.flip(aug_imgs, dims=[3])
    if torch.rand(1).item() < 0.5:
        aug_imgs = torch.flip(aug_imgs, dims=[2])

    rot_k = int(torch.randint(0, 4, (1,)).item())
    if rot_k > 0:
        aug_imgs = torch.rot90(aug_imgs, k=rot_k, dims=[2, 3])

    scale = 1.0 + (torch.rand(B, 1, 1, 1, device=images.device, dtype=images.dtype) - 0.5) * 0.15
    shift = (torch.rand(B, 1, 1, 1, device=images.device, dtype=images.dtype) - 0.5) * 0.10
    return aug_imgs * scale + shift


def prepare_isolated_ssl_csvs(raw_csv_path, work_dir, val_ratio=0.1, test_ratio=0.1, random_state=42):
    """
    Guarantees 100% Patient-Level Isolation (13,014 Train | 1,645 Val | 1,607 Test).
    """
    df = pd.read_csv(raw_csv_path)

    if "split" not in df.columns:
        print("⚙️ 'split' column not found in CSV; computing deterministic Patient-Level Split...")
        if "patient_id" not in df.columns:
            raise ValueError("❌ 'patient_id' column is missing from dataset CSV!")

        if "diabetic_retinopathy" in df.columns:
            label_col = "diabetic_retinopathy"
        elif "DR_ICDR" in df.columns:
            label_col = "DR_ICDR"
        else:
            label_col = df.columns[-1]

        patient_df = df.groupby("patient_id")[label_col].first().reset_index()
        patients = patient_df["patient_id"].values
        patient_labels = patient_df[label_col].values

        train_patients, temp_patients, _, temp_labels = train_test_split(
            patients,
            patient_labels,
            test_size=(val_ratio + test_ratio),
            random_state=random_state,
            stratify=patient_labels,
        )

        rel_test_ratio = test_ratio / (val_ratio + test_ratio)
        val_patients, test_patients = train_test_split(
            temp_patients,
            test_size=rel_test_ratio,
            random_state=random_state,
            stratify=temp_labels,
        )

        split_map = {p: "train" for p in train_patients}
        split_map.update({p: "val" for p in val_patients})
        split_map.update({p: "test" for p in test_patients})
        df["split"] = df["patient_id"].map(split_map)
    else:
        print(f"✅ Found existing 'split' column in: {os.path.basename(raw_csv_path)}")

    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    val_df = df[df["split"] == "val"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    train_pats = set(train_df["patient_id"].unique())
    val_pats = set(val_df["patient_id"].unique())
    test_pats = set(test_df["patient_id"].unique())
    assert len(train_pats.intersection(val_pats)) == 0, "Leakage between Train and Val!"
    assert len(train_pats.intersection(test_pats)) == 0, "Leakage between Train and Test!"

    os.makedirs(work_dir, exist_ok=True)
    train_csv_out = os.path.join(work_dir, "ssl_isolated_train_only.csv")
    val_csv_out = os.path.join(work_dir, "ssl_isolated_val_only.csv")

    train_df.to_csv(train_csv_out, index=False)
    val_df.to_csv(val_csv_out, index=False)

    print(
        f"🔒 Patient-Level SSL Isolation Verified:\n"
        f"   - TRAIN (SSL Active) : {len(train_df):5d} images ({len(train_pats):4d} patients)\n"
        f"   - VAL   (SSL Monitor): {len(val_df):5d} images ({len(val_pats):4d} patients)\n"
        f"   - TEST  (Locked Out) : {len(test_df):5d} images ({len(test_pats):4d} patients - NEVER LOADED)"
    )
    return train_csv_out, val_csv_out


class HybridMoCoVICRegEngine(nn.Module):
    """
    Collapse-Proof Hybrid MoCo-v2 + Scale-Aware VICReg Multimodal SSL Engine.
    """
    def __init__(self, embed_dim=256, queue_size=2048, temperature=0.10, fn_sim_threshold=0.99):
        super().__init__()
        self.queue_size = queue_size
        self.embed_dim = embed_dim
        self.temperature = temperature
        self.fn_sim_threshold = max(fn_sim_threshold, 0.99)

        self.register_buffer("img_queue", torch.randn(embed_dim, queue_size, dtype=torch.float32))
        self.register_buffer("tab_queue", torch.randn(embed_dim, queue_size, dtype=torch.float32))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

        self.img_queue = F.normalize(self.img_queue, dim=0, eps=1e-6)
        self.tab_queue = F.normalize(self.tab_queue, dim=0, eps=1e-6)

    @torch.no_grad()
    def update_momentum_encoder(self, query_model, key_model, m=0.996):
        for param_q, param_k in zip(query_model.parameters(), key_model.parameters()):
            if torch.isfinite(param_q.data).all():
                param_k.data.mul_(m).add_(param_q.detach().data, alpha=1.0 - m)

    @torch.no_grad()
    def enqueue_dequeue(self, key_img_emb, key_tab_emb):
        if not (torch.isfinite(key_img_emb).all() and torch.isfinite(key_tab_emb).all()):
            return

        batch_size = key_img_emb.shape[0]
        ptr = int(self.queue_ptr.item())

        img_norm = F.normalize(key_img_emb.detach().float(), dim=1, eps=1e-6)
        tab_norm = F.normalize(key_tab_emb.detach().float(), dim=1, eps=1e-6)

        if ptr + batch_size <= self.queue_size:
            self.img_queue[:, ptr:ptr + batch_size] = img_norm.T
            self.tab_queue[:, ptr:ptr + batch_size] = tab_norm.T
        else:
            rem = self.queue_size - ptr
            self.img_queue[:, ptr:] = img_norm[:rem].T
            self.tab_queue[:, ptr:] = tab_norm[:rem].T
            self.img_queue[:, :batch_size - rem] = img_norm[rem:].T
            self.tab_queue[:, :batch_size - rem] = tab_norm[rem:].T

        self.queue_ptr[0] = (ptr + batch_size) % self.queue_size

    def compute_vicreg_var_cov_loss(self, z_img, z_tab):
        batch_size, num_features = z_img.shape
        target_std = 1.0 / math.sqrt(num_features)

        std_img = torch.sqrt(z_img.var(dim=0, unbiased=False) + 1e-4)
        std_tab = torch.sqrt(z_tab.var(dim=0, unbiased=False) + 1e-4)
        var_loss = 0.5 * (
            torch.mean(F.relu(target_std - std_img)) +
            torch.mean(F.relu(target_std - std_tab))
        ) / target_std

        z_img_centered = z_img - z_img.mean(dim=0, keepdim=True)
        z_tab_centered = z_tab - z_tab.mean(dim=0, keepdim=True)
        cov_img = (z_img_centered.T @ z_img_centered) / max(batch_size - 1, 1)
        cov_tab = (z_tab_centered.T @ z_tab_centered) / max(batch_size - 1, 1)

        scale_factor = float(num_features)
        cov_loss = scale_factor * (
            off_diagonal(cov_img).pow(2).sum() + off_diagonal(cov_tab).pow(2).sum()
        ) / num_features

        return var_loss + cov_loss

    def compute_hybrid_loss(self, q_img, q_tab, k_img, k_tab, vicreg_weight=0.15):
        q_img_norm = F.normalize(q_img.float(), dim=1, eps=1e-6)
        q_tab_norm = F.normalize(q_tab.float(), dim=1, eps=1e-6)
        k_img_norm = F.normalize(k_img.detach().float(), dim=1, eps=1e-6)
        k_tab_norm = F.normalize(k_tab.detach().float(), dim=1, eps=1e-6)

        vicreg_loss = self.compute_vicreg_var_cov_loss(q_img_norm, q_tab_norm)

        batch_size = q_img_norm.shape[0]
        device = q_img_norm.device
        targets = torch.arange(batch_size, dtype=torch.long, device=device)

        queue_tab_detached = self.tab_queue.clone().detach()
        queue_img_detached = self.img_queue.clone().detach()

        # Safe False-Negative Masking ONLY on queue & ONLY if less than 5% of queue matches
        tab_sim_queue = k_tab_norm @ queue_tab_detached
        fn_mask = tab_sim_queue > self.fn_sim_threshold
        # Safety guard: if tabular embeddings are not yet diverse, disable fn_mask to prevent moco=0.0 collapse!
        if fn_mask.float().mean() > 0.05:
            fn_mask = torch.zeros_like(fn_mask, dtype=torch.bool)

        # 1. Cross-Modal MoCo Contrast (Image <-> Tabular)
        logits_i2t_batch = (q_img_norm @ k_tab_norm.T) / self.temperature
        logits_t2i_batch = (q_tab_norm @ k_img_norm.T) / self.temperature

        logits_i2t_queue = ((q_img_norm @ queue_tab_detached) / self.temperature).masked_fill(fn_mask, -1e4)
        logits_t2i_queue = ((q_tab_norm @ queue_img_detached) / self.temperature).masked_fill(fn_mask, -1e4)

        logits_i2t = torch.cat([logits_i2t_batch, logits_i2t_queue], dim=1)
        logits_t2i = torch.cat([logits_t2i_batch, logits_t2i_queue], dim=1)

        loss_cross = 0.5 * (F.cross_entropy(logits_i2t, targets) + F.cross_entropy(logits_t2i, targets))

        # 2. Intra-Modal Vision MoCo Contrast (NEVER masked - every retinal fundus is unique)
        logits_i2i_batch = (q_img_norm @ k_img_norm.T) / self.temperature
        logits_i2i_queue = (q_img_norm @ queue_img_detached) / self.temperature
        logits_i2i = torch.cat([logits_i2i_batch, logits_i2i_queue], dim=1)
        loss_intra_img = F.cross_entropy(logits_i2i, targets)

        moco_loss = 0.60 * loss_intra_img + 0.40 * loss_cross
        total_loss = moco_loss + vicreg_weight * vicreg_loss

        return total_loss, moco_loss, vicreg_loss


def load_config():
    for fname in ["config_dr3_v2.yaml", "config_dr3_v2_1.yaml", "config_dr3.yaml"]:
        fpath = os.path.join(CURRENT_DIR, fname)
        if os.path.exists(fpath):
            with open(fpath, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
    raise FileNotFoundError("Could not find config_dr3*.yaml in src/dr3/")


def clean_path(path_str):
    path_str = str(path_str)
    if os.path.isabs(path_str) and os.path.exists(path_str):
        return path_str
    while "../" in path_str:
        path_str = path_str.replace("../", "")
    return path_str.strip("/")


def resolve_path(raw_path, fallback_rel):
    cleaned = clean_path(raw_path)
    candidate = cleaned if os.path.isabs(cleaned) else os.path.join(PROJECT_ROOT, cleaned)
    if os.path.exists(candidate):
        return candidate
    return os.path.join(PROJECT_ROOT, fallback_rel)


def save_checkpoint(state, checkpoint_dir, is_best_val=False, is_best_train=False):
    os.makedirs(checkpoint_dir, exist_ok=True)
    latest_path = os.path.join(checkpoint_dir, "latest_checkpoint.pth")
    torch.save(state, latest_path)
    if is_best_val:
        best_path = os.path.join(checkpoint_dir, "best_model.pth")
        torch.save(state, best_path)
    if is_best_train:
        best_train_path = os.path.join(checkpoint_dir, "best_train_model.pth")
        torch.save(state, best_train_path)


@torch.no_grad()
def evaluate_ssl_validation(model, key_model, val_loader, ssl_engine, device, vicreg_w=0.15):
    """
    Evaluates SSL loss on unseen Validation patients.
    Keeps models in .train() mode inside torch.no_grad() so BatchNorm uses batch statistics
    just like MoCo training, preventing feature collapse.
    """
    model.train()
    key_model.train()
    total_l, moco_l, vic_l = 0.0, 0.0, 0.0
    steps = 0

    for batch in val_loader:
        images = batch["image"].to(device, non_blocking=True)
        tabular = batch["tabular"].to(device, non_blocking=True)
        masks = torch.zeros_like(batch["mask"]).to(device, non_blocking=True)

        with autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            q_img, q_tab = model(images, tabular, masks)
            key_images = apply_gpu_key_augmentation(images)
            k_img, k_tab = key_model(key_images, tabular, masks)

        loss, m_loss, v_loss = ssl_engine.compute_hybrid_loss(
            q_img, q_tab, k_img, k_tab, vicreg_weight=vicreg_w
        )
        if torch.isfinite(loss) and m_loss.item() > 1e-3:
            total_l += loss.item()
            moco_l += m_loss.item()
            vic_l += v_loss.item()
            steps += 1

    denom = max(steps, 1)
    return total_l / denom, moco_l / denom, vic_l / denom


def main():
    torch.backends.cudnn.benchmark = True
    config = load_config()
    ssl_cfg = config.get("ssl_training", {})
    ds_cfg = config.get("dataset", {})
    model_cfg = config.get("model", {})
    fusion_cfg = config.get("fusion", {})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ssl_img_size = int(ds_cfg.get("ssl_image_size", ds_cfg.get("image_size", 448)))
    batch_size = int(ssl_cfg.get("batch_size", 16))
    grad_accum_steps = int(ssl_cfg.get("grad_accum_steps", 8))
    queue_size = int(ssl_cfg.get("queue_size", 2048))
    moco_m = float(ssl_cfg.get("moco_momentum", 0.996))
    vicreg_w = float(ssl_cfg.get("vicreg_weight", 0.15))
    fn_sim_thresh = float(ssl_cfg.get("fn_sim_threshold", 0.99))
    warmup_epochs = int(ssl_cfg.get("warmup_queue_epochs", 2))
    modality_dropout_p = float(fusion_cfg.get("modality_dropout_p", 0.15))
    fixed_temp = float(model_cfg.get("temperature", 0.10))
    num_epochs = int(ssl_cfg.get("epochs", 120))
    patience = int(ssl_cfg.get("early_stopping_patience", 20))
    base_lr = float(ssl_cfg.get("learning_rate", 1e-4))
    weight_decay = float(ssl_cfg.get("weight_decay", 1e-4))
    save_every = int(ssl_cfg.get("save_every_n_epochs", 5))

    print(f"🚀 Training Isolated Patient-Level Hybrid MoCo-v2 + VICReg SSL | Size: {ssl_img_size}x{ssl_img_size}")
    print(f"🔒 Inductive Mode (Train Split Only) | Batch: {batch_size} (Accum: {grad_accum_steps}) | Queue: {queue_size}")

    raw_csv_path = resolve_path(ds_cfg.get("csv_path", ""), "data/raw/labels_brset_patient_split.csv")
    if not os.path.exists(raw_csv_path):
        raw_csv_path = resolve_path("data/raw/labels_brset.csv", "data/raw/labels_brset.csv")

    img_dir = resolve_path(ds_cfg.get("img_dir", ""), "data/raw/fundus_photos/")
    vision_weights = resolve_path(model_cfg.get("vision_weights", ""), "data/weights/flair_resnet.pth")
    checkpoint_dir = resolve_path(ssl_cfg.get("checkpoint_dir", ""), "data/processed/experiments_dr3_pure_ssl_v2_safe")
    os.makedirs(checkpoint_dir, exist_ok=True)

    train_csv_path, val_csv_path = prepare_isolated_ssl_csvs(raw_csv_path, checkpoint_dir)

    train_transform = transforms.Compose([
        transforms.Resize((ssl_img_size, ssl_img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((ssl_img_size, ssl_img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = BRSETMultimodalDataset(
        csv_file=train_csv_path,
        img_dir=img_dir,
        transform=train_transform,
        task_type="ssl",
        is_train=True,
        modality_dropout_p=modality_dropout_p,
    )

    val_dataset = BRSETMultimodalDataset(
        csv_file=val_csv_path,
        img_dir=img_dir,
        transform=val_transform,
        task_type="ssl",
        is_train=False,
        modality_dropout_p=0.0,
    )

    num_workers = int(ssl_cfg.get("num_workers", 4))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(num_workers > 0),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(num_workers > 0),
    )

    embed_dim = int(model_cfg.get("embed_dim", 256))
    num_tab = int(ds_cfg.get("num_tabular_features", 8))

    model = BRSETMultimodalSSL(
        embed_dim=embed_dim,
        num_tabular_features=num_tab,
        temperature=fixed_temp,
        vision_weights_path=vision_weights,
    ).to(device)

    if hasattr(model, "logit_scale"):
        model.logit_scale.requires_grad = False

    key_model = BRSETMultimodalSSL(
        embed_dim=embed_dim,
        num_tabular_features=num_tab,
        temperature=fixed_temp,
        vision_weights_path=vision_weights,
    ).to(device)
    key_model.load_state_dict(model.state_dict())
    for param in key_model.parameters():
        param.requires_grad = False
    key_model.train()

    for m in [model, key_model]:
        for submodule in m.vision_encoder.modules():
            if hasattr(submodule, "_forward_hooks"):
                submodule._forward_hooks.clear()

    ssl_engine = HybridMoCoVICRegEngine(
        embed_dim=embed_dim,
        queue_size=queue_size,
        temperature=fixed_temp,
        fn_sim_threshold=fn_sim_thresh,
    ).to(device)

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=base_lr,
        weight_decay=weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    history_file = os.path.join(checkpoint_dir, "ssl_history_moco_vicreg.csv")
    start_epoch = 0
    best_val_loss = float("inf")
    best_train_loss = float("inf")
    epochs_no_improve = 0
    checkpoint_path = os.path.join(checkpoint_dir, "latest_checkpoint.pth")

    if ssl_cfg.get("resume_from_checkpoint", False) and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        saved_best = checkpoint.get("best_val_loss", checkpoint.get("best_loss", float("inf")))
        # Guard against resuming from a collapsed (moco=0 -> loss < 1.0) checkpoint
        if math.isfinite(saved_best) and saved_best > 1.2:
            model.load_state_dict(checkpoint["model_state_dict"])
            if "key_model_state_dict" in checkpoint:
                key_model.load_state_dict(checkpoint["key_model_state_dict"])
            if "ssl_engine_state_dict" in checkpoint:
                ssl_engine.load_state_dict(checkpoint["ssl_engine_state_dict"], strict=False)
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
            if "scheduler_state_dict" in checkpoint:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                scheduler.T_max = num_epochs
            start_epoch = checkpoint["epoch"] + 1
            best_val_loss = saved_best
            best_train_loss = checkpoint.get("best_train_loss", saved_best)
            epochs_no_improve = checkpoint.get("epochs_no_improve", 0)
            print(f"🔄 Resumed SSL from Epoch {start_epoch} (Best Val Loss: {best_val_loss:.4f} | No Improve: {epochs_no_improve})")
        else:
            print("⚠️ Discarding invalid/collapsed checkpoint; starting fresh from Epoch 1.")
            with open(history_file, "w", encoding="utf-8") as f:
                f.write("epoch,lr,train_loss,train_moco,train_vicreg,val_loss,val_moco,val_vicreg,is_best_val,no_improve_count\n")
    else:
        with open(history_file, "w", encoding="utf-8") as f:
            f.write("epoch,lr,train_loss,train_moco,train_vicreg,val_loss,val_moco,val_vicreg,is_best_val,no_improve_count\n")

    for epoch in range(start_epoch, num_epochs):
        model.train()
        key_model.train()
        total_loss_sum, moco_sum, vicreg_sum = 0.0, 0.0, 0.0
        valid_steps = 0
        optimizer.zero_grad(set_to_none=True)

        progress_bar = tqdm(train_loader, desc=f"SSL Epoch {epoch+1:03d}/{num_epochs} [Train]", leave=False)
        for step, batch in enumerate(progress_bar):
            images = batch["image"].to(device, non_blocking=True)
            tabular = batch["tabular"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            with autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                q_img, q_tab = model(images, tabular, masks)
                with torch.no_grad():
                    key_images = apply_gpu_key_augmentation(images)
                    clean_masks = torch.zeros_like(masks)
                    k_img, k_tab = key_model(key_images, tabular, clean_masks)

            loss, moco_l, vicreg_l = ssl_engine.compute_hybrid_loss(
                q_img, q_tab, k_img, k_tab, vicreg_weight=vicreg_w
            )

            if torch.isfinite(loss):
                scaled_loss = loss / grad_accum_steps
                scaler.scale(scaled_loss).backward()
                ssl_engine.enqueue_dequeue(k_img, k_tab)

                total_loss_sum += loss.item()
                moco_sum += moco_l.item()
                vicreg_sum += vicreg_l.item()
                valid_steps += 1

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ssl_engine.update_momentum_encoder(model, key_model, m=moco_m)

            if valid_steps > 0:
                progress_bar.set_postfix({
                    "loss": f"{total_loss_sum / valid_steps:.4f}",
                    "moco": f"{moco_sum / valid_steps:.4f}",
                    "vic": f"{vicreg_sum / valid_steps:.4f}",
                })

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        denom = max(valid_steps, 1)
        avg_train_loss = total_loss_sum / denom
        avg_train_moco = moco_sum / denom
        avg_train_vicreg = vicreg_sum / denom

        val_loss, val_moco, val_vicreg = evaluate_ssl_validation(
            model, key_model, val_loader, ssl_engine, device, vicreg_w=vicreg_w
        )

        is_best_val = False
        is_best_train = False

        if (epoch + 1) <= warmup_epochs:
            epochs_no_improve = 0
            status_msg = f" ⏳ [Queue Warm-up {epoch+1}/{warmup_epochs}]"
            if (epoch + 1) == warmup_epochs:
                best_val_loss = val_loss
                best_train_loss = avg_train_loss
                is_best_val = True
                is_best_train = True
                status_msg = " 🌟 [Baseline Best Set]"
        else:
            if avg_train_loss < best_train_loss:
                best_train_loss = avg_train_loss
                is_best_train = True

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
                is_best_val = True
                status_msg = f" 🌟 [Best Val Saved: {best_val_loss:.4f}]"
            else:
                epochs_no_improve += 1
                status_msg = f" ⚠️ [No Val Improve: {epochs_no_improve}/{patience}] (Best Val: {best_val_loss:.4f})"

        with open(history_file, "a", encoding="utf-8") as f:
            f.write(
                f"{epoch+1},{current_lr:.6e},"
                f"{avg_train_loss:.4f},{avg_train_moco:.4f},{avg_train_vicreg:.4f},"
                f"{val_loss:.4f},{val_moco:.4f},{val_vicreg:.4f},"
                f"{int(is_best_val)},{epochs_no_improve}\n"
            )

        print(
            f"🏁 Epoch {epoch+1:03d}/{num_epochs} | "
            f"Train: {avg_train_loss:.4f} (MoCo:{avg_train_moco:.4f}, VIC:{avg_train_vicreg:.4f}) | "
            f"Val: {val_loss:.4f} (MoCo:{val_moco:.4f}, VIC:{val_vicreg:.4f}){status_msg}"
        )

        if (epoch + 1) % save_every == 0 or is_best_val or is_best_train:
            checkpoint_state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "key_model_state_dict": key_model.state_dict(),
                "ssl_engine_state_dict": ssl_engine.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_loss": best_val_loss,
                "best_train_loss": best_train_loss,
                "best_loss": best_val_loss,
                "epochs_no_improve": epochs_no_improve,
                "config": config,
            }
            save_checkpoint(checkpoint_state, checkpoint_dir, is_best_val=is_best_val, is_best_train=is_best_train)

        if epochs_no_improve >= patience:
            print(f"🛑 Early stopping triggered at Epoch {epoch+1}! No Val SSL improvement for {patience} epochs.")
            break


if __name__ == "__main__":
    main()