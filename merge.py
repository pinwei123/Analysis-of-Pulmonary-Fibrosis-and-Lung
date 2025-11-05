import pandas as pd
import re

# 讀取 lung_df（前面處理好的表格）
lung_df = pd.read_csv("/wei/lung/csv/FVC.csv")

# 讀取 nii_paths.csv（只有一欄叫 nifti_path）
nii_df = pd.read_csv("/wei/lung/csv/roi_fibrosis_healthy.csv")

# 定義解析函數
def parse_path(path):
    parts = path.split("/")
    try:
        # DB_PatientId
        patient_id = parts[5]   # e.g. "601649"
        # 從最後一層名稱找 StudyDate
        match = re.search(r"_(\d{8})_", parts[-1])
        study_date = match.group(1) if match else None
    except Exception as e:
        print(f"⚠️ 無法解析: {path} ({e})")
        patient_id, study_date = None, None
    return patient_id, study_date

# 套用解析
nii_df[["DB_PatientId", "StudyDate"]] = nii_df["nifti_path"].apply(lambda x: pd.Series(parse_path(x)))

# 先印出來檢查前 10 筆
print(nii_df.head(10))

# 再轉成字串，避免 merge 出錯
nii_df["DB_PatientId"] = nii_df["DB_PatientId"].astype(str)
nii_df["StudyDate"] = nii_df["StudyDate"].astype(str)
lung_df["DB_PatientId"] = lung_df["DB_PatientId"].astype(str)
lung_df["StudyDate"] = lung_df["StudyDate"].astype(str)

# 合併
merged = pd.merge(lung_df, nii_df, on=["DB_PatientId", "StudyDate"], how="left")

# 存檔
merged.to_csv("lung_with_paths.csv", index=False)
print("✅ 已合併完成，結果存到 lung_with_paths.csv")
