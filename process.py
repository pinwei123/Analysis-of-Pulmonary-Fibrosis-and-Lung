import re
from pathlib import Path
import pydicom
import numpy as np
import cv2
from tqdm import tqdm

# ===============★ 只改這兩行 ★==============
DATA_ROOT = Path("/dataset/lung/ILD-53-DICOM-LABEL")   # 你的資料最上層
MASK_ROOT = Path("/dataset/lung/label_mask")          # mask 輸出根目錄
# ===========================================

SERIES_PAT = re.compile(r"^\d+_(\d{8})_(\d{6})$")  # 0001_20250604_142031

def latest_series(series_dirs):
    """選出日期＋時間最新的 series；若沒抓到合法日期，直接取最後一個"""
    def key(p: Path):
        m = SERIES_PAT.match(p.name)
        return (m.group(1), m.group(2)) if m else ("00000000", "000000")
    return max(series_dirs, key=key)

def find_series_dirs(root: Path):
    """遞迴尋找所有符合命名 & 含 .dcm 的 series 目錄"""
    series_dirs = []
    for p in root.rglob("*"):
        if not p.is_dir():
            continue
        if not SERIES_PAT.match(p.name):
            continue
        if any(f.suffix.lower() == ".dcm" for f in p.iterdir()):
            series_dirs.append(p)
    return series_dirs

def group_by_exam(series_dirs):
    """根據 series 上一層 (exam) 做分組"""
    exam_dict = {}
    for s in series_dirs:
        exam = s.parent  # exam 目錄
        exam_dict.setdefault(exam, []).append(s)
    return exam_dict

def save_mask(mask_arr: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), mask_arr)

def build_masks_for_series(series_dir: Path):
    """對單一 series 產生 mask"""
    for dcm_path in series_dir.glob("*.dcm"):
        try:
            ds = pydicom.dcmread(str(dcm_path))
            if ds.PhotometricInterpretation != "RGB":
                continue  # 跳過非 RGB
            arr = ds.pixel_array
            # planar=1 可能是 (3,H,W)
            if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
                arr = np.transpose(arr, (1, 2, 0))

            is_gray = (arr[:, :, 0] == arr[:, :, 1]) & (arr[:, :, 1] == arr[:, :, 2])
            mask = (~is_gray).astype(np.uint8) * 255

            rel_path = dcm_path.relative_to(DATA_ROOT)
            mask_filename = f"{rel_path.stem}_mask.png"
            out_path = MASK_ROOT / rel_path.parent / mask_filename
            save_mask(mask, out_path)
        except Exception as e:
            print(f"[Error] {dcm_path}: {e}")

def main():
    print("🔍 掃描 series 目錄中…")
    series_dirs = find_series_dirs(DATA_ROOT)
    exam_dict   = group_by_exam(series_dirs)

    for exam, s_list in tqdm(exam_dict.items(), desc="Exam folders"):
        lbl_series = latest_series(s_list)
        build_masks_for_series(lbl_series)

    print("\n✅ 全部完成！mask 已輸出到：", MASK_ROOT)

if __name__ == "__main__":
    main()
