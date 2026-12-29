import os
import pandas as pd
from sklearn.model_selection import train_test_split

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))


def main():
    raw_csv = os.path.join(PROJECT_ROOT, "data/raw/labels_brset.csv")
    if not os.path.exists(raw_csv):
        raw_csv = os.path.join(PROJECT_ROOT, "data/raw/labels_brset_patient_split.csv")
    out_csv = os.path.join(PROJECT_ROOT, "data/raw/labels_brset_patient_split_v5.csv")

    df = pd.read_csv(raw_csv)
    if "split" in df.columns:
        df = df.drop(columns=["split"])

    df["_dr3"] = df["DR_ICDR"].apply(lambda v: 0 if int(v) == 0 else (1 if int(v) in (1, 2, 3) else 2))

    # Patient-level stratification on (max 3-class DR severity x primary acquisition camera)
    pat_df = df.groupby("patient_id").agg(
        dr3_max=("_dr3", "max"),
        cam=("camera", "first"),
    ).reset_index()
    pat_df["strat"] = pat_df["dr3_max"].astype(str) + "_" + pat_df["cam"].astype(str)

    tr_p, tmp_p = train_test_split(pat_df, test_size=0.20, random_state=42, stratify=pat_df["strat"])
    va_p, te_p = train_test_split(tmp_p, test_size=0.50, random_state=42, stratify=tmp_p["strat"])

    split_map = {p: "train" for p in tr_p["patient_id"]}
    split_map.update({p: "val" for p in va_p["patient_id"]})
    split_map.update({p: "test" for p in te_p["patient_id"]})

    df["split"] = df["patient_id"].map(split_map)

    # Strict patient-level zero-leakage verification
    p_tr = set(df.loc[df["split"] == "train", "patient_id"])
    p_va = set(df.loc[df["split"] == "val", "patient_id"])
    p_te = set(df.loc[df["split"] == "test", "patient_id"])
    assert len(p_tr & p_va) == 0 and len(p_tr & p_te) == 0 and len(p_va & p_te) == 0

    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        pdr = sub[sub["_dr3"] == 2]
        npdr = sub[sub["_dr3"] == 1]
        print(
            f"{sp.upper():5s} | Imgs:{len(sub):5d} | Pats:{sub['patient_id'].nunique():4d} | "
            f"N:{(sub['_dr3']==0).sum():5d} NP:{len(npdr):3d} P:{len(pdr):3d} | "
            f"PDR Comorb-Recorded:{pdr['comorbidities'].notna().mean()*100:5.1f}%"
        )

    df.drop(columns=["_dr3"]).to_csv(out_csv, index=False)
    print(f"✅ Saved balanced DR3×Camera patient-level split to: {out_csv}")


if __name__ == "__main__":
    main()