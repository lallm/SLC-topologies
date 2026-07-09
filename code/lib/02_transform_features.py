#### 02_transform_features.py
#### Applies log/logit transformations and standardization to raw aggregated features.
#### Reads:  aggregation_tabular/aggregated_features_RAW_untransformed.csv
####         (produced by 01_aggregation.py)
#### Writes: aggregation_tabular/agg_final.csv   (merged, untransformed, with labels)
####         aggregation_tabular/agg_trans.csv   (transformed and standardized)
####
#### Transformations follow mapper.proc_pcc4mlDIA():
####   proportions (Prop_*)        -> logit
####   geometric (RMSD, planarity) -> log
####   counts (hb, sb, ...)        -> log(x + 1)
####   MMGBSA means/sums, RMSF     -> identity (kept as-is)
####
#### Run from repo root: python code/02_transform_features.py
#### or from a notebook: %run code/02_transform_features.py

import sys
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE_DIR, 'code', 'lib'))
import mapper

AGG_RAW  = os.path.join(BASE_DIR, 'aggregation_tabular', 'aggregated_features_RAW_untransformed.csv')
AGG_FINAL = os.path.join(BASE_DIR, 'aggregation_tabular', 'agg_final.csv')
AGG_TRANS = os.path.join(BASE_DIR, 'aggregation_tabular', 'agg_trans.csv')


#### Step 1: Load raw aggregated data
print('## Step 1: Loading raw aggregated data')
dfrm = mapper.readfiletopdfrm(AGG_RAW)
print(f'  Shape: {dfrm.shape}')

#### Step 2: Save agg_final (untransformed, with labels)
dfrm.to_csv(AGG_FINAL, index=False)
print(f'  Saved agg_final.csv ({dfrm.shape})')

#### Step 3: Apply transformations via mapper.proc_pcc4mlDIA
print('\n## Step 2: Applying transformations')
skip_cols  = ['ExpID', mapper.col4tmlab, mapper.col4eratelab]
skip_cols += list(dfrm.select_dtypes(include=['object']).columns)
skip_cols  = list(set(skip_cols))
dfrm_trans = dfrm.copy()
numeric_df = dfrm_trans.drop(columns=[c for c in skip_cols if c in dfrm_trans.columns])
numeric_df = mapper.proc_pcc4mlDIA(numeric_df)
for col in numeric_df.columns:
    dfrm_trans[col] = numeric_df[col]

#### Step 4: Standardize all numeric feature columns
print('\n## Step 3: Standardizing features')
label_cols = ['ExpID', mapper.col4tmlab, mapper.col4eratelab]
feat_cols  = [c for c in dfrm_trans.columns if c not in label_cols and dfrm_trans[c].dtype != object]


#### Impute NaN/inf with column median before scaling
X = dfrm_trans[feat_cols].to_numpy(dtype=float)
for j in range(X.shape[1]):
    col = X[:, j]
    fin = col[np.isfinite(col)]
    if len(fin) > 0:
        med = np.median(fin)
        col[~np.isfinite(col)] = med
        X[:, j] = col

X_scaled = StandardScaler().fit_transform(X)
dfrm_trans[feat_cols] = X_scaled

#### Step 5: Save
dfrm_trans.to_csv(AGG_TRANS, index=False)
print(f'  Saved agg_trans.csv ({dfrm_trans.shape})')
print('\nDone. Run notebooks 03 and 04 next.')
