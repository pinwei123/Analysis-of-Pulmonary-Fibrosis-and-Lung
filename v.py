import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import os

def plot_nii_grid(file1, file2, save_path="grid.png", n_cols=5):
    # 讀取 nii.gz
    img1 = nib.load(file1).get_fdata()
    img2 = nib.load(file2).get_fdata()
    
    assert img1.shape == img2.shape, "兩個影像 shape 不同，無法對齊"
    
    # 正規化到 [0,1] 方便顯示
    def normalize(img):
        img = img.astype(np.float32)
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        return img
    
    img1 = normalize(img1)
    img2 = normalize(img2)
    
    depth = img1.shape[2]
    
    # 隨機抽一些切片 (或取均勻間隔)
    n_slices = n_cols * 2  # 每列兩張 (file1 vs file2)，所以總共顯示 n_cols 個切片
    indices = np.linspace(0, depth-1, n_cols, dtype=int)
    
    fig, axes = plt.subplots(2, n_cols, figsize=(3*n_cols, 6))
    
    for i, idx in enumerate(indices):
        axes[0, i].imshow(img1[:, :, idx].T, cmap="gray", origin="lower")
        axes[0, i].set_title(f"File1 slice {idx}")
        axes[0, i].axis("off")
        
        axes[1, i].imshow(img2[:, :, idx].T, cmap="gray", origin="lower")
        axes[1, i].set_title(f"File2 slice {idx}")
        axes[1, i].axis("off")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"已保存圖片: {save_path}")

if __name__ == "__main__":
    file1 = "/dataset/lung/ILD_nii/有反應組/19901269/19901269/29537_20250205/0607_20250205_141303/0607_20250205_141303.nii.gz"
    file2 = "/dataset/lung/ILD_nii/有反應組/19901269/19901269/29537_20250205/0607_20250205_141303/0607_20250205_141303_mask.nii.gz"
    plot_nii_grid(file1, file2, save_path="compare_grid.png", n_cols=10)

#/dataset/lung/ILD_nii/有反應組/19901269/19901269/29537_20250205/0607_20250205_141303/0607_20250205_141303.nii.gz,/dataset/lung/ILD_nii/有反應組/19901269/19901269/29537_20250205/0607_20250205_141303/0607_20250205_141303_mask.nii.gz
#/dataset/lung/ILD_nii/有反應組/19901269/19901269/41209_20230912/0005_20230912_114512/0005_20230912_114512.nii.gz,/dataset/lung/ILD_nii/有反應組/19901269/19901269/41209_20230912/0005_20230912_114512/0005_20230912_114512_mask.nii.gz