import pandas as pd
import radiomics
from radiomics import featureextractor
import os

# 輸入 CSV (含有 nifti_path, mask_3D_path)
csv_path = "roi_fibrosis_healthy.csv"
df = pd.read_csv(csv_path)

# 輸出 CSV
output_csv = "radiomics_lung(healthy).csv"

# 建立 PyRadiomics 的 extractor
# 這裡使用預設設定，你可以額外載入 YAML config
extractor = featureextractor.RadiomicsFeatureExtractor()
extractor.settings['label'] = 255  # 因為你的前景是 255，不是 1
print("Enabled features:", extractor.enabledFeatures)
print("Enabled image types:", extractor.enabledImagetypes)

records = []

for idx, row in df.iterrows():
    image_path = row["nifti_path"]
    mask_path = row["mask_path_healthy"]

    if not os.path.exists(image_path) or not os.path.exists(mask_path):
        print(f"Skip missing file: {image_path}, {mask_path}")
        continue

    try:
        result = extractor.execute(image_path, mask_path)
        # 只取出特徵 (排除 general info)
        features = {k: v for k, v in result.items() if k.startswith("original") or k.startswith("wavelet")}

        # 加入檔案資訊
        features["nifti_path"] = image_path
        features["mask_path_healthy"] = mask_path

        records.append(features)

        print(f"Extracted features from {image_path}")
    except Exception as e:
        print(f"Error processing {image_path}: {e}")

# 存成 DataFrame
df_features = pd.DataFrame(records)
df_features.to_csv(output_csv, index=False)
print(f"✅ Saved features to {output_csv}, total {len(df_features)} cases")
