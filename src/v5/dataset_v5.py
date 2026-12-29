import os
import json
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

TABULAR_COLS_V5 = [
    "patient_age",
    "patient_sex",
    "diabetes",
    "diabetes_time_y",
    "insuline",
    "hypertension",
    "diabetes_type1",
]


def detect_image_column(df: pd.DataFrame) -> str:
    for col in ["image_id", "image_path", "image", "file_name"]:
        if col in df.columns:
            return col
    return df.columns[0]


def parse_clinical_dataframe_v5(df: pd.DataFrame):
    """
    Parses 7 purely systemic clinical variables with silent-missingness correction:
      - In BRSET, `diabetes` is derived from `comorbidities`. Whenever `comorbidities` is NaN
        (50.6% of records, 97.4% of NIKON NF5050), clinical history was NOT collected, yet CSV
        encodes `diabetes='No'`. We explicitly map `diabetes`, `hypertension`, and `diabetes_type1`
        to NaN (mask=0) whenever `comorbidities` is NaN.
      - Fixes Brazilian decimal commas ('0,5' -> 0.5) and '1O' typo in `diabetes_time_y`.
      - Strictly excludes eye-grading columns (`macula`, `optic_disc`, `vessels`) to prevent leakage.
    """
    out = df.copy()
    has_comorb = out["comorbidities"].notna().to_numpy()
    comorb_low = out["comorbidities"].fillna("").astype(str).str.lower()

    # 1. Patient age
    age = pd.to_numeric(out.get("patient_age", np.nan), errors="coerce").to_numpy(dtype=np.float64)

    # 2. Patient sex (1=Male -> 1.0, 2=Female -> 0.0)
    sex = (
        out["patient_sex"]
        .astype(str)
        .str.lower()
        .str.strip()
        .map(lambda x: 1.0 if x in ("1", "1.0", "m", "male") else (0.0 if x in ("2", "2.0", "0", "0.0", "f", "female") else np.nan))
        .to_numpy(dtype=np.float64)
    )

    # 3. Diabetes (masked as NaN when comorbidities history was not recorded)
    dm_raw = out["diabetes"].astype(str).str.lower().str.strip().isin(["yes", "1", "1.0", "true", "sim"]).to_numpy()
    diabetes = np.where(has_comorb, dm_raw.astype(np.float64), np.nan)

    # 4. Diabetes duration (years)
    dt_str = (
        out["diabetes_time_y"]
        .astype(str)
        .str.strip()
        .str.replace(",", ".", regex=False)
        .replace({"1O": "10", "Não": np.nan, "não": np.nan, "nao": np.nan, "nan": np.nan, "": np.nan})
    )
    dt_years = pd.to_numeric(dt_str, errors="coerce").to_numpy(dtype=np.float64)

    # 5. Insulin use
    insuline = (
        out["insuline"]
        .astype(str)
        .str.lower()
        .str.strip()
        .map(lambda x: 1.0 if x in ("yes", "1", "1.0", "true", "sim") else (0.0 if x in ("no", "0", "0.0", "false", "não", "nao") else np.nan))
        .to_numpy(dtype=np.float64)
    )

    # 6. Systemic hypertension (from comorbidities, masked when unrecorded)
    htn_raw = comorb_low.str.contains("hypertension|hipertens").to_numpy()
    hypertension = np.where(has_comorb, htn_raw.astype(np.float64), np.nan)

    # 7. Type 1 diabetes indicator (from comorbidities, masked when unrecorded)
    dm1_raw = comorb_low.str.contains("diabetes1|type 1|dm1").to_numpy()
    diabetes_type1 = np.where(has_comorb, dm1_raw.astype(np.float64), np.nan)

    raw_tab = np.column_stack([age, sex, diabetes, dt_years, insuline, hypertension, diabetes_type1])
    mask = (~np.isnan(raw_tab)).astype(np.float32)

    labels = np.array(
        [0 if int(v) == 0 else (1 if int(v) in (1, 2, 3) else 2) for v in out["DR_ICDR"].values],
        dtype=np.int64,
    )
    return raw_tab, mask, labels, has_comorb.astype(np.bool_)


class TrainOnlyObservedScalerV5:
    """Computes mean/std strictly on OBSERVED training values; maps missing entries to 0.0."""

    def __init__(self, feature_names=None):
        self.feature_names = list(feature_names) if feature_names is not None else list(TABULAR_COLS_V5)
        self.mean_ = None
        self.scale_ = None

    def fit(self, raw_tab: np.ndarray, mask: np.ndarray):
        n_feats = raw_tab.shape[1]
        means = np.zeros(n_feats, dtype=np.float64)
        stds = np.ones(n_feats, dtype=np.float64)
        for j in range(n_feats):
            obs = mask[:, j] > 0.5
            if obs.sum() > 0:
                vals = raw_tab[obs, j]
                means[j] = float(np.mean(vals))
                s = float(np.std(vals, ddof=0))
                stds[j] = s if s > 1e-6 else 1.0
        self.mean_ = means
        self.scale_ = stds
        return self

    def transform(self, raw_tab: np.ndarray, mask: np.ndarray) -> np.ndarray:
        z = np.zeros_like(raw_tab, dtype=np.float32)
        for j in range(raw_tab.shape[1]):
            obs = mask[:, j] > 0.5
            if obs.sum() > 0:
                z[obs, j] = ((raw_tab[obs, j] - self.mean_[j]) / self.scale_[j]).astype(np.float32)
        return z

    def inverse_transform(self, z_tab: np.ndarray) -> np.ndarray:
        return np.asarray(z_tab, dtype=np.float64) * self.scale_[None, :] + self.mean_[None, :]

    def save(self, json_path: str):
        os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {"feature_names": self.feature_names, "mean": self.mean_.tolist(), "scale": self.scale_.tolist()},
                f,
                indent=2,
            )


def verify_and_load_master_split_v5(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "split" not in df.columns or "patient_id" not in df.columns:
        raise ValueError("Master CSV must contain 'patient_id' and 'split' columns.")
    p_tr = set(df.loc[df["split"] == "train", "patient_id"].unique())
    p_va = set(df.loc[df["split"] == "val", "patient_id"].unique())
    p_te = set(df.loc[df["split"] == "test", "patient_id"].unique())
    assert len(p_tr & p_va) == 0 and len(p_tr & p_te) == 0 and len(p_va & p_te) == 0, "Patient leakage detected!"
    return df


def fit_train_only_scaler_v5(full_df: pd.DataFrame) -> TrainOnlyObservedScalerV5:
    train_df = full_df[full_df["split"] == "train"].reset_index(drop=True)
    raw_tr, msk_tr, _, _ = parse_clinical_dataframe_v5(train_df)
    return TrainOnlyObservedScalerV5(TABULAR_COLS_V5).fit(raw_tr, msk_tr)


def subset_train_indices_v5(train_labels: np.ndarray, percent: float, min_samples: int = 20, random_state: int = 42):
    n_total = len(train_labels)
    all_idx = np.arange(n_total, dtype=np.int64)
    if percent >= 100.0:
        return all_idx

    df_tmp = pd.DataFrame({"idx": all_idx, "label": train_labels})
    total_target = int(n_total * (percent / 100.0))

    alloc = {}
    for cls_id, grp in df_tmp.groupby("label"):
        n_cls = max(min_samples, min(len(grp), int(len(grp) * (percent / 100.0))))
        alloc[cls_id] = n_cls

    diff = sum(alloc.values()) - total_target
    largest = max(alloc, key=alloc.get)
    alloc[largest] -= diff

    sampled = [grp.sample(n=alloc[cls_id], random_state=random_state)["idx"].values for cls_id, grp in df_tmp.groupby("label")]
    final_idx = np.concatenate(sampled)
    np.random.RandomState(random_state).shuffle(final_idx)
    return final_idx


class BRSETDatasetV5(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        img_dir: str,
        scaler: TrainOnlyObservedScalerV5,
        transform=None,
        key_transform=None,
        task_type: str = "dr_3class",
        is_train: bool = True,
        modality_dropout_p: float = 0.0,
        dual_view: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.scaler = scaler
        self.transform = transform
        self.key_transform = key_transform if key_transform is not None else transform
        self.task_type = task_type
        self.is_train = is_train
        self.modality_dropout_p = float(modality_dropout_p)
        self.dual_view = bool(dual_view)

        self.img_col = detect_image_column(self.df)
        self.tabular_cols = list(TABULAR_COLS_V5)

        self.raw_tabular, self.missing_mask, self.labels, self.has_comorb = parse_clinical_dataframe_v5(self.df)
        self.tabular_data = self.scaler.transform(self.raw_tabular, self.missing_mask)
        self.patient_ids = self.df["patient_id"].values
        self.image_ids = self.df[self.img_col].astype(str).str.strip().values

    def __len__(self):
        return len(self.df)

    def _load_pil(self, idx: int) -> Image.Image:
        img_name = self.image_ids[idx]
        if not any(img_name.lower().endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".bmp")):
            img_name = f"{img_name}.jpg"
        return Image.open(os.path.join(self.img_dir, img_name)).convert("RGB")

    def __getitem__(self, idx: int):
        pil_img = self._load_pil(idx)
        img_q = self.transform(pil_img) if self.transform is not None else pil_img

        tab_clean = torch.tensor(self.tabular_data[idx], dtype=torch.float32)
        mask_clean = torch.tensor(self.missing_mask[idx], dtype=torch.float32)
        tab_active = tab_clean.clone()
        mask_active = mask_clean.clone()

        if self.is_train and self.modality_dropout_p > 0.0:
            if self.task_type == "ssl":
                obs_idx = torch.nonzero(mask_clean > 0.5, as_tuple=False).flatten()
                if len(obs_idx) > 1:
                    keep = (torch.rand(len(obs_idx)) > self.modality_dropout_p).float()
                    if keep.sum() == 0:
                        keep[torch.randint(0, len(obs_idx), (1,)).item()] = 1.0
                    drop_mask = torch.zeros_like(mask_clean)
                    drop_mask[obs_idx] = keep
                    tab_active = tab_clean * drop_mask
                    mask_active = mask_clean * drop_mask
            else:
                if torch.rand(1).item() < self.modality_dropout_p:
                    tab_active = torch.zeros_like(tab_clean)
                    mask_active = torch.zeros_like(mask_clean)

        sample = {
            "image": img_q,
            "tabular": tab_active,
            "mask": mask_active,
            "tabular_clean": tab_clean,
            "mask_clean": mask_clean,
            "has_comorb": torch.tensor(bool(self.has_comorb[idx]), dtype=torch.bool),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
            "patient_id": int(self.patient_ids[idx]),
            "image_id": self.image_ids[idx],
        }
        if self.dual_view:
            sample["image_key"] = self.key_transform(pil_img) if self.key_transform is not None else img_q
        return sample