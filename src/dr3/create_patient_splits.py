import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(SRC_DIR)

def clean_path(p):
    p = str(p)
    while "../" in p:
        p = p.replace("../", "")
    return p.strip("/")

def main():
    # مسیر فایل CSV اصلی
    csv_path = os.path.join(PROJECT_ROOT, "data/raw/labels_brset.csv")
    
    # مسیر فایل خروجی که قراره بسازیم
    output_path = os.path.join(PROJECT_ROOT, "data/raw/labels_brset_patient_split.csv")
    
    print(f"🔍 Reading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)
    
    if 'patient_id' not in df.columns:
        raise ValueError("❌ 'patient_id' column is missing!")
        
    if 'diabetic_retinopathy' in df.columns:
        label_col = 'diabetic_retinopathy'
    elif 'DR_ICDR' in df.columns:
        label_col = 'DR_ICDR'
    else:
        label_col = df.columns[-1]

    print(f"📊 Total images: {len(df)}")
    print(f"🧑‍🤝‍🧑 Unique patients: {df['patient_id'].nunique()}")

    # 1. گروه بندی بر اساس بیمار (انتخاب لیبل غالب یا اولین لیبل برای هر بیمار)
    patient_df = df.groupby('patient_id')[label_col].first().reset_index()
    
    patients = patient_df['patient_id'].values
    patient_labels = patient_df[label_col].values

    # 2. تقسیم‌بندی بیماران (80% Train | 10% Val | 10% Test)
    val_ratio = 0.1
    test_ratio = 0.1
    
    train_patients, temp_patients, _, temp_labels = train_test_split(
        patients, patient_labels, 
        test_size=(val_ratio + test_ratio), 
        random_state=42, 
        stratify=patient_labels
    )
    
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_patients, test_patients = train_test_split(
        temp_patients, 
        test_size=relative_test_ratio, 
        random_state=42, 
        stratify=temp_labels
    )

    # 3. ایجاد یک دیکشنری برای مپ کردن patient_id به split مربوطه
    split_map = {}
    for p in train_patients:
        split_map[p] = 'train'
    for p in val_patients:
        split_map[p] = 'val'
    for p in test_patients:
        split_map[p] = 'test'

    # 4. اضافه کردن ستون split به دیتاست اصلی
    df['split'] = df['patient_id'].map(split_map)

    # 5. ذخیره دیتاست جدید
    df.to_csv(output_path, index=False)
    
    print("\n✅ Patient-Level Split Summary (Images per split):")
    print(df['split'].value_counts())
    print(f"\n💾 New CSV saved with 'split' column at: {output_path}")

if __name__ == "__main__":
    main()