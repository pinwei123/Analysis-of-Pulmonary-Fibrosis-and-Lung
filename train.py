# train_xgb_radiomics.py
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_validate, RandomizedSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, make_scorer
from sklearn.base import BaseEstimator, TransformerMixin

from xgboost import XGBRegressor

# ========== USER CONFIG ==========
lung_csv = "/wei/lung/csv/radiomics_lung(healthy).csv"       # lung ROI radiomics
fib_csv  = "/wei/lung/csv/radiomics_fibrosis.csv"   # fibrosis ROI radiomics
gt_csv   = "/wei/lung/csv/FVC.csv"            # must contain 'nifti_path' and 'FVC'
merge_key = "nifti_path"
target_col = "FVC"

out_dir = Path("xgb_radiomics_outputs")
out_dir.mkdir(parents=True, exist_ok=True)

random_state = 42
test_size = 0.2  # proportion for held-out test set
# =================================

def prefix_features(df, prefix, exclude_cols=[merge_key, "mask_path"]):
    """Add prefix to feature column names, excluding merge_key & mask_path."""
    cols = [c for c in df.columns if c not in exclude_cols]
    rename = {c: f"{prefix}__{c}" for c in cols}
    return df.rename(columns=rename)

# -----------------------
# TopKFeatureSelector: sklearn Transformer that selects top-k features by XGBoost importance
# This selector is "fit" on each training fold inside CV (no leakage).
# -----------------------
class TopKFeatureSelector(BaseEstimator, TransformerMixin):
    """
    Select top-k features by training an internal XGBoost on the provided (X, y).
    Expects X as a pandas DataFrame (so column names are preserved).
    k: int number of features to keep, or 'all' to keep all features.
    estimator_params: dict of params to pass into the temporary XGB used for importance ranking.
    """
    def __init__(self, k=30, estimator_params=None, random_state=42):
        self.k = k
        self.estimator_params = estimator_params or {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05, "n_jobs": 1}
        self.random_state = random_state
        self.selected_features_ = None

    def fit(self, X, y=None):
        # Expect X as DataFrame to preserve column names
        if not hasattr(X, "columns"):
            X = pd.DataFrame(X)
        params = dict(self.estimator_params)
        params["random_state"] = self.random_state
        xgb_tmp = XGBRegressor(objective="reg:squarederror", **params)
        # fit on the provided training fold
        xgb_tmp.fit(X, y)
        importances = xgb_tmp.feature_importances_
        feat_names = X.columns.to_numpy()
        idx_sorted = np.argsort(importances)[::-1]
        n_feats = len(feat_names)

        # determine k
        if self.k in [None, "all"]:
            k = n_feats
        else:
            try:
                k = int(self.k)
            except Exception:
                k = n_feats
            if k <= 0:
                k = n_feats
            k = min(k, n_feats)

        top_idx = idx_sorted[:k]
        self.selected_features_ = feat_names[top_idx].tolist()
        return self

    def transform(self, X):
        if not hasattr(X, "columns"):
            X = pd.DataFrame(X)
        if self.selected_features_ is None:
            return X
        return X.loc[:, self.selected_features_]

    def get_support(self):
        return self.selected_features_

# -----------------------
# 1) load csvs
# -----------------------
df_lung = pd.read_csv(lung_csv)
df_fib  = pd.read_csv(fib_csv)
df_gt   = pd.read_csv(gt_csv)

print("Raw counts - lung rows:", len(df_lung), "fib rows:", len(df_fib), "gt rows:", len(df_gt))

# 2) prefix (avoid name collision)
df_l = prefix_features(df_lung, "lung")
df_f = prefix_features(df_fib,  "fib")

# ensure merge_key exists
assert merge_key in df_l.columns and merge_key in df_f.columns and merge_key in df_gt.columns, \
    f"merge_key '{merge_key}' must exist in all CSVs"

# 3) merge features (outer), then join ground truth by inner
df_feat = pd.merge(df_l, df_f, on=merge_key, how="outer")
print("Merged feature rows (volume-level):", len(df_feat))

df_all = pd.merge(df_feat, df_gt[[merge_key, target_col]], on=merge_key, how="inner")
print("After merging with ground truth (cases with FVC):", len(df_all))

# 4) Prepare feature matrix X and target y
exclude = {merge_key, target_col}
for candidate in ["mask_path", "lung__mask_path", "fib__mask_path"]:
    if candidate in df_all.columns:
        exclude.add(candidate)

feat_cols = [c for c in df_all.columns if c not in exclude]
print("Number of raw feature columns:", len(feat_cols))

X_all = df_all[feat_cols].copy()
y_all = df_all[target_col].values
ids_all = df_all[merge_key].values  # for later saving

# 5) Coerce to numeric (non-numeric -> NaN)
X_all = X_all.apply(pd.to_numeric, errors="coerce")

# 6) Remove constant columns (zero variance) and columns with too many NaNs
thresh = int(0.5 * X_all.shape[0])
cols_before = X_all.shape[1]
X_all = X_all.loc[:, X_all.isna().sum() <= thresh]
print(f"Dropped {cols_before - X_all.shape[1]} cols with >50% missing (from all data)")

vt = VarianceThreshold(threshold=0.0)
X_tmp = X_all.fillna(X_all.median())
vt.fit(X_tmp)
keep_mask = vt.get_support()
keep_cols = X_all.columns[keep_mask].tolist()
print(f"Dropping {X_all.shape[1] - len(keep_cols)} constant columns")
X_all = X_all[keep_cols]

# 7) Final feature list (before any external importance filtering)
final_features = X_all.columns.tolist()
print("Final feature count (before importance filtering):", len(final_features))

# 8) Split into train / test BEFORE any tuning or feature-selection-from-external
X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
    X_all, y_all, ids_all, test_size=test_size, random_state=random_state
)
print(f"Split: train {len(X_train)} rows, test {len(X_test)} rows")

# 9) Build pipeline: selector -> imputer -> scaler -> xgboost
# NOTE: selector expects DataFrame; pipeline will pass DataFrame since X_train is DataFrame
selector_estimator_params = {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.05, "n_jobs": 1}
pipe = Pipeline([
    ("selector", TopKFeatureSelector(k=30, estimator_params=selector_estimator_params, random_state=random_state)),
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", XGBRegressor(objective="reg:squarederror", random_state=random_state, n_jobs=1))
])

# build candidate ks based on feature count
n_features = X_train.shape[1]
candidate_ks = []
for v in [5, 10, 15, 20, 30, 50]:
    if v <= n_features:
        candidate_ks.append(v)
half = max(1, n_features // 2)
candidate_ks.append(half)
candidate_ks.append(n_features)
candidate_ks = sorted(list(set(candidate_ks)))

param_dist = {
    "selector__k": candidate_ks,
    "model__n_estimators": [100, 200, 500],
    "model__max_depth": [3, 5, 7, 9],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__subsample": [0.6, 0.8, 1.0],
    "model__colsample_bytree": [0.6, 0.8, 1.0],
    "model__reg_alpha": [0, 0.1, 1.0],
    "model__reg_lambda": [1.0, 10.0]
}

# 10) Baseline CV with default XGB (no tuning) on TRAIN to get quick estimate
cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
scoring = {"MAE": "neg_mean_absolute_error", "R2": "r2"}

print("Running baseline cross-validation with default XGB (no tuning) on training set...")
baseline_scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
base_mae = -baseline_scores["test_MAE"].mean()
base_r2 = baseline_scores["test_R2"].mean()
print(f"Baseline CV (train) MAE: {base_mae:.4f}, R2: {base_r2:.4f}")

# 11) Hyperparameter tuning (RandomizedSearchCV) on TRAIN only
print("Starting RandomizedSearchCV for XGBoost on training set (this may take a while)...")
rs = RandomizedSearchCV(pipe, param_distributions=param_dist, n_iter=20, cv=cv,
                        scoring="neg_mean_absolute_error", random_state=random_state, n_jobs=-1, verbose=1)
rs.fit(X_train, y_train)
print("Best params:", rs.best_params_)
print("Best CV MAE (neg) on training:", rs.best_score_)

# save cv results
try:
    pd.DataFrame(rs.cv_results_).to_csv(out_dir / "random_search_cv_results.csv", index=False)
    print("Saved RandomizedSearchCV results to random_search_cv_results.csv")
except Exception:
    pass

best_model = rs.best_estimator_

# 12) Evaluate best_model with CV on TRAIN (report MAE, RMSE, R2)
print("Evaluating best model with 5-fold CV on training set...")
scores = cross_validate(best_model, X_train, y_train, cv=cv, scoring=scoring, return_train_score=False, n_jobs=-1)
mae_cv = -scores["test_MAE"].mean()
mse_scores = cross_validate(best_model, X_train, y_train, cv=cv, scoring=make_scorer(mean_squared_error), n_jobs=-1)
rmse_cv = np.sqrt(mse_scores["test_score"].mean())
r2_cv = scores["test_R2"].mean()
print(f"Tuned model CV (train) -> MAE: {mae_cv:.4f}, RMSE: {rmse_cv:.4f}, R2: {r2_cv:.4f}")

# 13) Fit best model on TRAIN and save predictions for train
print("Fitting best model on training dataset...")
best_model.fit(X_train, y_train)
y_train_pred = best_model.predict(X_train)

out_pred_train_df = pd.DataFrame({
    merge_key: ids_train,
    "FVC_true": y_train,
    "FVC_pred": y_train_pred,
    "residual": y_train - y_train_pred
})
out_pred_train_df.to_csv(out_dir / "predictions_on_train_split.csv", index=False)
print("Saved predictions (train):", out_dir / "predictions_on_train_split.csv")

# 14) Evaluate on held-out TEST set
print("Evaluating best model on held-out test set...")
y_test_pred = best_model.predict(X_test)
test_mae = mean_absolute_error(y_test, y_test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_r2 = r2_score(y_test, y_test_pred)
print(f"Test set -> MAE: {test_mae:.4f}, RMSE: {test_rmse:.4f}, R2: {test_r2:.4f}")

out_pred_test_df = pd.DataFrame({
    merge_key: ids_test,
    "FVC_true": y_test,
    "FVC_pred": y_test_pred,
    "residual": y_test - y_test_pred
})
out_pred_test_df.to_csv(out_dir / "predictions_on_test_split.csv", index=False)
print("Saved predictions (test):", out_dir / "predictions_on_test_split.csv")

# 15) scatter plots: train and test
plt.figure(figsize=(6, 6))
plt.scatter(y_train, y_train_pred, alpha=0.7, edgecolor="k")
mn = min(np.min(y_train), np.min(y_train_pred))
mx = max(np.max(y_train), np.max(y_train_pred))
plt.plot([mn, mx], [mn, mx], "r--", label="Ideal")
plt.xlabel("True FVC")
plt.ylabel("Predicted FVC")
plt.title("True vs Predicted FVC (Train set)")
plt.legend()
plt.tight_layout()
plt.savefig(out_dir / "scatter_true_vs_pred_train.png", dpi=150)
plt.close()
print("Saved scatter plot (train):", out_dir / "scatter_true_vs_pred_train.png")

plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_test_pred, alpha=0.7, edgecolor="k")
mn = min(np.min(y_test), np.min(y_test_pred))
mx = max(np.max(y_test), np.max(y_test_pred))
plt.plot([mn, mx], [mn, mx], "r--", label="Ideal")
plt.xlabel("True FVC")
plt.ylabel("Predicted FVC")
plt.title("True vs Predicted FVC (Test set)")
plt.legend()
plt.tight_layout()
plt.savefig(out_dir / "scatter_true_vs_pred_test.png", dpi=150)
plt.close()
print("Saved scatter plot (test):", out_dir / "scatter_true_vs_pred_test.png")

# 16) residual plot and distribution check
plt.figure(figsize=(6,4))
plt.scatter(y_test, y_test - y_test_pred, alpha=0.7)
plt.axhline(0, color='r', linestyle='--')
plt.xlabel("True FVC")
plt.ylabel("Residual (True - Pred)")
plt.title("Residuals on Test Set")
plt.tight_layout()
plt.savefig(out_dir / "residuals_test.png", dpi=150)
plt.close()
print("Saved residual plot (test):", out_dir / "residuals_test.png")

plt.figure(figsize=(6,4))
plt.hist(y_train, bins=10, alpha=0.6, label='Train')
plt.hist(y_test, bins=10, alpha=0.6, label='Test')
plt.xlabel("FVC")
plt.ylabel("Count")
plt.legend()
plt.title("Train vs Test FVC Distribution")
plt.tight_layout()
plt.savefig(out_dir / "fvc_distribution.png", dpi=150)
plt.close()
print("Saved FVC distribution plot:", out_dir / "fvc_distribution.png")

# 17) Feature importance (from the underlying xgboost model fitted on training)
xgb_model = best_model.named_steps["model"]
try:
    # final selected features (from selector inside best_model)
    try:
        selected = best_model.named_steps["selector"].selected_features_
        pd.DataFrame({"selected_feature": selected}).to_csv(out_dir / "selected_features_by_cv.csv", index=False)
        print("Saved selected features (from best estimator) to selected_features_by_cv.csv")
    except Exception:
        selected = final_features

    importances = xgb_model.feature_importances_
    # map importances to selected features order
    fi_df = pd.DataFrame({"feature": selected, "importance": importances})
    fi_df = fi_df.sort_values("importance", ascending=False)
    fi_df.to_csv(out_dir / "feature_importances_from_train_model.csv", index=False)
    print("Saved feature importances to", out_dir / "feature_importances_from_train_model.csv")
    # plot top 30
    topn = min(30, len(fi_df))
    plt.figure(figsize=(8, topn*0.25 + 2))
    plt.barh(fi_df["feature"].values[:topn][::-1], fi_df["importance"].values[:topn][::-1])
    plt.title("Top feature importances (XGBoost, trained on train set)")
    plt.tight_layout()
    plt.savefig(out_dir / "feature_importances_top_train.png", dpi=150)
    plt.close()
except Exception as e:
    print("Could not extract feature importances:", e)

# 18) Save model & preprocessing state (trained on train split)
joblib.dump(best_model, out_dir / "xgb_pipeline_best_on_train.joblib")
print("Saved model pipeline to", out_dir / "xgb_pipeline_best_on_train.joblib")

# 19) Save CV fold results (from evaluation on training CV)
pd.DataFrame({"fold_mae": -scores["test_MAE"], "fold_r2": scores["test_R2"]}).to_csv(out_dir / "cv_fold_scores_on_train.csv", index=False)
print("Saved CV fold scores (train)")

# 20) Save final test metrics summary
with open(out_dir / "test_metrics.txt", "w") as f:
    f.write(f"Test MAE: {test_mae:.6f}\n")
    f.write(f"Test RMSE: {test_rmse:.6f}\n")
    f.write(f"Test R2: {test_r2:.6f}\n")
print("Saved test metrics summary")

print("Done. Outputs in:", out_dir)
