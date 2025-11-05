#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import pandas as pd
import numpy as np
import SimpleITK as sitk
from lungmask import LMInferer

# ===== 參數設定 =====
csv_log       = 'output_paths.csv'   # 先前產出的 NIfTI 路徑清單（需有欄位 nifti_path）
mask_log_csv  = 'mask_paths.csv'     # 要輸出的 mask 路徑清單
inferer       = LMInferer()          # lungmask U-net 模型

# 讀取所有 NIfTI 的路徑
df = pd.read_csv(csv_log)

# 記錄輸出
mask_records = []

def make_mask_path(nifti_path: str) -> str:
    """回傳與輸入同路徑、同副檔名的 _mask 檔名"""
    if nifti_path.endswith('.nii.gz'):
        base = nifti_path[:-7]
        ext = '.nii.gz'
    elif nifti_path.endswith('.nii'):
        base = nifti_path[:-4]
        ext = '.nii'
    else:
        # 未知副檔名，預設寫成 .nii.gz
        base = nifti_path
        ext = '.nii.gz'
    return f"{base}_mask{ext}"

for _, row in df.iterrows():
    nifti_path = row.get('nifti_path', '')
    if not isinstance(nifti_path, str) or not os.path.exists(nifti_path):
        print(f"跳過：無效或不存在 → {nifti_path}")
        continue

    mask_path = make_mask_path(nifti_path)
    print(f"🩺 分割：{os.path.basename(nifti_path)} → {os.path.basename(mask_path)}")

    # 1) 讀入原影像（SimpleITK.Image）
    img = sitk.ReadImage(nifti_path)
    size_xyz = img.GetSize()          # (x, y, z)

    # 2) 執行肺部分割（回傳 NumPy 陣列）
    seg_arr = inferer.apply(img)      # 通常 shape = (z, y, x)

    # 3) 確認維度順序是否為 (z, y, x)，必要時轉置
    expected_zyx = (size_xyz[2], size_xyz[1], size_xyz[0])
    if seg_arr.shape == expected_zyx:
        arr_zyx = seg_arr
    elif seg_arr.shape == size_xyz:
        # 如果回傳的是 (x, y, z)，轉成 (z, y, x)
        arr_zyx = np.transpose(seg_arr, (2, 1, 0))
    else:
        print(f"⚠️ 維度不匹配，原影像 size(x,y,z)={size_xyz}，分割結果 shape={seg_arr.shape}，跳過：{nifti_path}")
        continue

    # 轉成 uint8（label 圖）
    arr_zyx = arr_zyx.astype(np.uint8)

    # 4) 轉回 SimpleITK.Image，並複製空間資訊
    mask_img = sitk.GetImageFromArray(arr_zyx)  # 期望輸入為 (z, y, x)
    # 複製座標/方向/像素間距（更簡潔且不易漏）
    mask_img.CopyInformation(img)

    # 5) 正確寫檔（使用 ImageFileWriter，一次只傳一個 Image，符合 Execute(image) 原型）
    writer = sitk.ImageFileWriter()
    writer.SetFileName(mask_path)
    writer.SetUseCompression(True)    # .nii.gz
    # 如需控制壓縮等級（部分版本提供）：writer.SetCompressionLevel(1)
    writer.Execute(mask_img)

    # 記錄
    mask_records.append({
        'nifti_path': nifti_path,
        'mask_path': mask_path
    })

# 寫出所有 mask 路徑
pd.DataFrame(mask_records).to_csv(mask_log_csv, index=False, encoding='utf-8-sig')
print(f"✅ 已將所有 mask 路徑儲存到：{mask_log_csv}")
