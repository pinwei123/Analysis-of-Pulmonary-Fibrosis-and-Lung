import os
import pandas as pd
import numpy as np
import nibabel as nib
import cv2
from pathlib import Path

# CSV 路徑
csv_path = "mask_to_nii.csv"
# 新的 3D mask root
new_mask_root = Path("/dataset/lung/label_mask_3D")
# 新 CSV 存放路徑
new_csv_path = "masks_3D.csv"

df = pd.read_csv(csv_path)

# 用來存新 CSV 的 list
records = []

def rotate_affine_90(affine, shape, k=-1):
    """
    更新 affine 以符合在 (x,y) 平面旋轉 90 度
    k = -1: 順時針
    k = 1 : 逆時針
    """
    H, W = shape[:2]
    
    if k == -1:  # 順時針
        rot = np.array([[0, 1, 0],
                        [-1, 0, 0],
                        [0, 0, 1]])
        trans = np.array([[H-1],
                          [0],
                          [0]])
    elif k == 1:  # 逆時針
        rot = np.array([[0, -1, 0],
                        [1, 0, 0],
                        [0, 0, 1]])
        trans = np.array([[0],
                          [W-1],
                          [0]])
    else:
        raise ValueError("k must be ±1")
    
    new_affine = affine.copy()
    new_affine[:3, :3] = affine[:3, :3] @ rot
    new_affine[:3, 3:4] = affine[:3, :3] @ trans + affine[:3, 3:4]
    return new_affine

# 按照 NIfTI 路徑分組
for nii_path_str, group in df.groupby("nifti_path"):
    nii_path = Path(nii_path_str)
    # 讀取原始 NIfTI
    nii_img = nib.load(str(nii_path))
    nii_data = nii_img.get_fdata()
    shape = nii_data.shape  # (X, Y, Z)
    
    # 預先建立空的 3D mask (同原 NIfTI)
    mask_3d = np.zeros(shape, dtype=np.uint8)
    
    # 按照檔名排序 PNG（假設檔名包含 slice info）
    png_paths = sorted(group["mask"].tolist())
    
    # 檢查 PNG 數量是否和 Z 軸一致
    if len(png_paths) != shape[2]:
        print(f"Warning: {nii_path} slice count {shape[2]} != {len(png_paths)} masks")
    
    for idx, png_path in enumerate(png_paths):
        png = cv2.imread(png_path, cv2.IMREAD_UNCHANGED)
        # 如果 PNG 大小不一樣，需要 resize
        if png.shape != shape[:2]:
            png = cv2.resize(png, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        mask_3d[:, :, idx] = png
    
    # 儲存新的 3D mask
    # 建立對應資料夾
    relative_path = nii_path.relative_to("/dataset/lung/ILD_nii")
    save_path = new_mask_root / relative_path.parent / (relative_path.stem + "_mask.nii.gz")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    mask_3d = np.rot90(mask_3d, k=-1, axes=(0,1))  # 整個 volume 旋轉
    # 更新 affine
    new_affine = rotate_affine_90(nii_img.affine, mask_3d.shape, k=-1)
    new_nii = nib.Nifti1Image(mask_3d, affine=nii_img.affine, header=nii_img.header)
    nib.save(new_nii, str(save_path))
    print(f"Saved 3D mask to {save_path}")

    # 記錄到 CSV
    records.append({
        "nifti_path": str(nii_path),
        "mask_3D_path": str(save_path)
    })

# 生成新的 CSV
new_df = pd.DataFrame(records)
new_df.to_csv(new_csv_path, index=False)
print(f"Saved new CSV to {new_csv_path}")
