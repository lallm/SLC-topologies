"""
ppi_utils.py — Reusable functions for TM coverage / PPI classification analysis.

Import in notebooks:
    from ppi_utils import (
        compute_max_segment_coverage,
        run_rf_classifier,
        get_feature_importance,
        plot_fi,
        feature_stability_runs,
        plot_shap,
    )
"""

import sys
import os
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import Counter

from sklearn.ensemble import RandomForestClassifier as RFC
from sklearn.model_selection import StratifiedKFold as SKF, GridSearchCV as GSCV
from sklearn.preprocessing import LabelEncoder, label_binarize, StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc,
)
from sklearn.svm import SVC


#  These are set by the notebook at import time 
# The notebook does: import ppi_utils; ppi_utils.df_agg = df_agg; etc.
df_agg     = None   # aggregated features DataFrame
tm_lookup  = None   # dict: ProtID -> [(start, end, length), ...]
mlib       = None   # ml_lib module
COL        = {}     # label  hex color
skfo       = None   # outer CV splitter
skfi       = None   # inner CV splitter
rfc_grid   = None   # RFC hyperparameter grid
svc_grid   = None   # SVC hyperparameter grid

# Feature importance metric columns and their display labels
active_valcols = [
    'RFC_gini_importance', 'RFC_entropy_importance', 'RFC_logloss_importance',
    'SVC_auc', 'SVC_acc', 'SVC_Shannon','Bayes_logodds'
]
METRIC_LABELS = {
    'RFC_gini_importance':    'RFC gini importance',
    'RFC_entropy_importance': 'RFC entropy importance',
    'RFC_logloss_importance': 'RFC log loss importance',
    'SVC_auc':                'SVC-AUC',
    'SVC_acc':                'SVC-Gen. Acc.',
    'SVC_Shannon':            'SVC-Shannon',
    'Bayes_logodds':        'Bayes log-odds',
}
DROP_COLS = ['ExpID', 'Transmembrane', 'GMM_Label_Combined', 'AF_Fraction_Disordered',
             'AF_Ranking_Score', 'AF_Seed_Name', 'AF_Has_Clash', 'AF_ipTM', 'AF_pTM',
             'AF_pDockQ', 'AF_Contacts', 'MD', 'MD_MMGBSA_Err_of_Mean',
             'PPI_Name', 'ProtID1', 'ProtID2', 'User', 'Date', 'InterfaceLength']

########################################################################################
# 1. TM Segment Coverage
########################################################################################

def fetch_tm_regions(prot_id):
    """
    Query the UniProt REST API for TM helix annotations of a given protein.

    Returns a list of (start, end) tuples, or an empty list if the protein
    has no TM annotation or the request fails.
    """
    try:
        r = requests.get(f'https://rest.uniprot.org/uniprotkb/{prot_id}.json', timeout=10)
        if r.status_code != 200:
            return []
        return [
            (f['location']['start']['value'], f['location']['end']['value'])
            for f in r.json().get('features', [])
            if f['type'] == 'Transmembrane'
        ]
    except Exception:
        return []


def compute_max_segment_coverage(prot_id, interface_residues):
    """
    For a given protein ID, compute the maximum TM-segment coverage fraction
    across all its annotated TM segments.

    Returns NaN if the protein has no TM annotation.
    """
    segments = tm_lookup.get(str(prot_id), [])
    if not segments:
        return np.nan
    return max(
        sum(1 for r in interface_residues if s <= r <= e) / length
        for s, e, length in segments
    )


def build_coverage_table(df_res, annot, tm_cache, min_iface=10):
    """
    Compute per-ExpID, per-chain TM segment coverage from residue-level data.

    Parameters
    ----------
    df_res    : residue DataFrame with columns [ExpID, Chain, ProtID, ResID, MD_is_interface]
    annot     : annotation DataFrame with columns [ExpID, Transmembrane_B]
    tm_cache  : TM cache DataFrame with column [ProtID] (one row per TM helix)
    min_iface : minimum interface residues per chain (complexes below are dropped)

    Returns
    -------
    df_wide   : wide DataFrame with all columns
    df_tm     : TM-only subset (Transmembrane_B == True)
    df_non_tm : non-TM subset (Transmembrane_B == False)
    """
    iface = df_res[df_res['MD_is_interface'] == True].copy()

    records = []
    for exp_id, grp in iface.groupby('ExpID'):
        for chain in ['A', 'B']:
            cg = grp[grp['Chain'] == chain]
            if cg.empty:
                continue
            records.append({
                'ExpID':                exp_id,
                'Chain':                chain,
                'ProtID':               cg['ProtID'].iloc[0],
                'n_iface':              cg['ResID'].nunique(),
                'max_segment_coverage': compute_max_segment_coverage(
                    cg['ProtID'].iloc[0], set(cg['ResID'].tolist()))
            })
    df_cov = pd.DataFrame(records)

    # pivot coverage
    df_wide = df_cov.pivot_table(
        index='ExpID', columns='Chain', values='max_segment_coverage'
    ).reset_index()
    df_wide.columns = ['ExpID', 'cov_A', 'cov_B']
    df_wide['cov_combined'] = df_wide[['cov_A', 'cov_B']].mean(axis=1, skipna=True)

    # pivot n_iface
    n_iface = df_cov.pivot_table(
        index='ExpID', columns='Chain', values='n_iface'
    ).reset_index()
    n_iface.columns = ['ExpID', 'n_iface_A', 'n_iface_B']
    df_wide = df_wide.merge(n_iface, on='ExpID', how='left')

    # n_tm_helices per chain
    tm_helix_count = tm_cache.groupby('ProtID').size().reset_index(name='n_tm_helices')

    prot_a = df_cov[df_cov['Chain'] == 'A'][['ExpID', 'ProtID']].copy()
    prot_a = prot_a.merge(tm_helix_count, on='ProtID', how='left')
    prot_a = prot_a.rename(columns={'ProtID': 'ProtID_A', 'n_tm_helices': 'n_tm_helices_A'})
    df_wide = df_wide.merge(prot_a[['ExpID', 'ProtID_A', 'n_tm_helices_A']], on='ExpID', how='left')

    prot_b = df_cov[df_cov['Chain'] == 'B'][['ExpID', 'ProtID']].copy()
    prot_b = prot_b.merge(tm_helix_count, on='ProtID', how='left')
    prot_b = prot_b.rename(columns={'ProtID': 'ProtID_B', 'n_tm_helices': 'n_tm_helices_B'})
    df_wide = df_wide.merge(prot_b[['ExpID', 'ProtID_B', 'n_tm_helices_B']], on='ExpID', how='left')

    # annotation + filter
    df_wide = df_wide.merge(annot[['ExpID', 'Transmembrane_B']], on='ExpID', how='left')
    df_wide = df_wide[
        (df_wide['n_iface_A'] >= min_iface) & (df_wide['n_iface_B'] >= min_iface)
    ].copy()
    df_wide.loc[df_wide['Transmembrane_B'] == False, 'cov_B'] = np.nan

    df_tm     = df_wide[df_wide['cov_B'].notna() & (df_wide['Transmembrane_B'] == True)].copy()
    df_non_tm = df_wide[df_wide['Transmembrane_B'] == False].copy()
    df_non_tm['label'] = 'Soluble'

    return df_wide, df_tm, df_non_tm


########################################################################################
# 2. Threshold Sensitivity
########################################################################################

def threshold_sensitivity(df_tm, thresholds=None):
    """
    Run nested-CV RFC over a range of thresholds; return results DataFrame
    and the threshold with the best macro F1.
    """
    from sklearn.metrics import f1_score as f1s
    if thresholds is None:
        thresholds = np.arange(0.10, 1.00, 0.10)

    sens_results = []
    for t in thresholds:
        df_t = df_tm.copy()
        df_t['label'] = np.where(
            (df_t['cov_A'] >= t) & (df_t['cov_B'] >= t), 'Both-High',
            np.where((df_t['cov_A'] < t) & (df_t['cov_B'] < t), 'Both-Low', 'Mixed'))

        counts = df_t['label'].value_counts()
        if counts.min() < 20:
            continue

        df_ml = df_t[['ExpID', 'label']].merge(df_agg, on='ExpID', how='inner')
        le    = LabelEncoder()
        y     = le.fit_transform(df_ml['label'])
        X     = df_ml.drop(columns=[c for c in DROP_COLS + ['label'] if c in df_ml.columns]).select_dtypes(include=[np.number]).to_numpy(dtype=float)
        X     = np.where(np.isfinite(X), X, np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0))

        all_y_true, all_y_pred = [], []
        for tr_idx, te_idx in skfo.split(X, y):
            scaler = StandardScaler()
            X_tr   = scaler.fit_transform(X[tr_idx])
            X_te   = scaler.transform(X[te_idx])
            gs     = GSCV(RFC(), rfc_grid, cv=skfi, scoring='accuracy', n_jobs=-1)
            gs.fit(X_tr, y[tr_idx])
            all_y_true.extend(y[te_idx])
            all_y_pred.extend(gs.best_estimator_.predict(X_te))

        f1_per = f1s(all_y_true, all_y_pred, average=None, labels=range(len(le.classes_)))
        macro  = f1s(all_y_true, all_y_pred, average='macro')
        cls_map = {name: i for i, name in enumerate(le.classes_)}

        sens_results.append({
            't':          t,
            'acc_overall': accuracy_score(all_y_true, all_y_pred),
            'macro_f1':   macro,
            'f1_bh':      f1_per[cls_map.get('Both-High', 0)],
            'f1_mix':     f1_per[cls_map.get('Mixed',     0)],
            'f1_bl':      f1_per[cls_map.get('Both-Low',  0)],
            'n_bh':       counts.get('Both-High', 0),
            'n_mix':      counts.get('Mixed',     0),
            'n_bl':       counts.get('Both-Low',  0),
        })

    df_sens = pd.DataFrame(sens_results)
    best_t  = df_sens.loc[df_sens['macro_f1'].idxmax(), 't']
    return df_sens, best_t


def plot_threshold_sensitivity(df_sens, best_t, figures_dir=None, tag='threshold_sensitivity'):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df_sens['t'], df_sens['f1_bh'],   color=COL.get('Both-High', 'red'),   lw=2, marker='o', label='Both-High')
    ax.plot(df_sens['t'], df_sens['f1_mix'],  color=COL.get('Mixed', 'orange'),    lw=2, marker='o', label='Mixed')
    ax.plot(df_sens['t'], df_sens['f1_bl'],   color=COL.get('Both-Low', 'blue'),   lw=2, marker='o', label='Both-Low')
    ax.plot(df_sens['t'], df_sens['macro_f1'],color='black', lw=2, marker='s', linestyle='--', label='Macro F1')
    ax.axvline(best_t, color='gray', linestyle=':', lw=1.5, label=f'Best t={best_t:.2f}')
    ax.set_xlabel('Threshold', fontsize=11)
    ax.set_ylabel('F1 Score', fontsize=11)
    ax.set_title('Threshold Sensitivity — 3-Class TM-Only', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if figures_dir:
        plt.savefig(f'{figures_dir}/{tag}.png', dpi=150, bbox_inches='tight')
    plt.show()


########################################################################################
#  Default classifier with predict_proba 
########################################################################################
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

class DefClassifierProba(BaseEstimator, ClassifierMixin):
    """Majority-class baseline compatible with mlib.crossvalprobs (needs predict_proba)."""
    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.unqlab_ = np.unique(y)
        self.P_ = np.array([np.sum(y == lab) for lab in self.unqlab_], dtype=float)
        self.P_ /= self.P_.sum()
        self.predlab_ = self.unqlab_[np.argmax(self.P_)]
        return self
    def predict(self, X):
        check_is_fitted(self, ['P_', 'unqlab_', 'predlab_'])
        X = check_array(X)
        return np.repeat(self.predlab_, X.shape[0])
    def predict_proba(self, X):
        check_is_fitted(self, ['P_', 'unqlab_', 'predlab_'])
        X = check_array(X)
        return np.tile(self.P_, (X.shape[0], 1))
    def score(self, X, y):
        X, y = check_X_y(X, y)
        return np.sum(self.predict(X) == y) / len(y)

########################################################################################
# 3. Classifier
########################################################################################

def run_rf_classifier(df_labels, label_col, title, figures_dir, results_tag):
    """
    Merge labels with df_agg, run nested CV (RFC + SVC), plot ROC + confusion matrix.

    Returns: y_true, y_pred, y_prob, label_encoder, X, feat_cols
    """
    df_ml = df_labels.merge(df_agg, on='ExpID', how='inner')
    print(f'\n=== {title} ===')
    print(f'n={len(df_ml)}  |  Classes:\n{df_ml[label_col].value_counts()}')

    le = LabelEncoder()
    y  = le.fit_transform(df_ml[label_col])
    drop = [c for c in DROP_COLS + [label_col] if c in df_ml.columns]
    feat_cols = [c for c in df_ml.columns if c not in drop and df_ml[c].dtype != object]
    X = df_ml[feat_cols].to_numpy(dtype=float)
    col_med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
    X = np.where(np.isfinite(X), X, col_med)
    X = StandardScaler().fit_transform(X)

    classifiers = {
        'RFC': GSCV(RFC(),                 rfc_grid, cv=skfi, scoring='accuracy', n_jobs=-1),
        'SVC': GSCV(SVC(probability=True), svc_grid, cv=skfi, scoring='accuracy', n_jobs=-1),
    }

    #  Default (majority-class) baseline 
    # Predicts the most frequent class for every sample using cross-validation.
    # This gives the true chance-level accuracy for an imbalanced dataset
    # (always better than 1/n_classes when classes are unequal in size).
    from collections import Counter
    majority_class = Counter(y).most_common(1)[0][0]
    acc_def = 100.0 * np.sum(majority_class == y) / y.shape[0]
    #y_def   = mlib.crossvalprobs(mlib.DefClassifier(), X, y, cv=skfo, verbosity=False)
    #acc_def = 100.0 * np.sum(y_def.argmax(axis=1) == y) / y.shape[0]
    print(f'\n  --- Default classifier (majority-class baseline) ---')
    print(f'  Accuracy: {acc_def:.2f}%')

    results = {}
    for clf_name, gs in classifiers.items():
        print(f'\n  --- {clf_name} ---')
        P  = mlib.crossvalprobs(gs, X, y, cv=skfo, verbosity=False)
        yp = P.argmax(axis=1)
        try:
            auc_val = roc_auc_score(y, P[:, 1]) if len(le.classes_) == 2 \
                      else roc_auc_score(y, P, multi_class='ovr', average='macro')
        except Exception:
            auc_val = np.nan
        print(f'  Accuracy: {accuracy_score(y, yp):.4f}  (baseline: {acc_def:.2f}%)')
        print(f'  AUC:      {auc_val:.4f}')
        print(classification_report(y, yp, target_names=le.classes_))
        results[clf_name] = (y, yp, P)

    all_y_true, all_y_pred, all_y_prob = results['RFC']
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(title, fontsize=12, fontweight='bold')
    cls_colors = [COL.get(c, '#888888') for c in le.classes_]

    if len(le.classes_) == 2:
        fpr, tpr, _ = roc_curve(all_y_true, all_y_prob[:, 1])
        axes[0].plot(fpr, tpr, color=cls_colors[1], lw=2,
                     label=f'{le.classes_[1]} (AUC={auc(fpr,tpr):.3f})')
    else:
        '''
        label_binarize(all_y_true, classes=np.arange(len(le.classes_))) → creates the binary indicator matrix (one column per class)
        y_bin[:, i] the 0/1 true labels for class i (OvR)
        all_y_prob[:, i] the predicted probability of class i from the RFC
        roc_curve(...) computes fpr/tpr for that one class
        the for loop repeats this for every class, giving one curve per class on the same axes
        '''
        y_bin = label_binarize(all_y_true, classes=np.arange(len(le.classes_)))
        for i, (cls, col) in enumerate(zip(le.classes_, cls_colors)):
            fpr, tpr, _ = roc_curve(y_bin[:, i], all_y_prob[:, i])
            axes[0].plot(fpr, tpr, color=col, lw=2,
                         label=f'{cls} (AUC={auc(fpr,tpr):.3f})')

    axes[0].plot([0, 1], [0, 1], 'k--', lw=1)
    axes[0].set_xlabel('FPR', fontsize=11)
    axes[0].set_ylabel('TPR', fontsize=11)
    axes[0].set_title('ROC Curves (RFC)', fontsize=12)
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    ConfusionMatrixDisplay(
        confusion_matrix(all_y_true, all_y_pred), display_labels=le.classes_
    ).plot(ax=axes[1], colorbar=False, cmap='Blues')
    axes[1].set_title('Confusion Matrix (RFC)', fontsize=12)
    axes[1].tick_params(axis='x', rotation=15)

    plt.tight_layout()
    plt.savefig(f'{figures_dir}/{results_tag}_roc_cm.png', dpi=150, bbox_inches='tight')
    plt.show()

    return all_y_true, all_y_pred, all_y_prob, le, X, feat_cols

########################################################################################
# 4. Run full classifiers
########################################################################################
def run_full_classifier(df_labels, label_col, title, figures_dir, results_tag):
    """
    Run SVC, MLPC, GPC, RFC with nested CV, plot combined ROC curve.
    Returns: results dict, rocstore, le, X, feat_cols
    """
    from sklearn.svm import SVC
    from sklearn.neural_network import MLPClassifier as MLPC
    from sklearn.gaussian_process import GaussianProcessClassifier as GPC
    from sklearn.gaussian_process.kernels import RBF, Matern
    from sklearn.ensemble import RandomForestClassifier as RFC
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

    df_ml = df_labels.merge(df_agg, on='ExpID', how='inner')
    print(f'\n=== {title} ===')
    print(f'n={len(df_ml)}  |  Classes:\n{df_ml[label_col].value_counts()}')

    le = LabelEncoder()
    y  = le.fit_transform(df_ml[label_col])
    drop = [c for c in DROP_COLS + [label_col] if c in df_ml.columns]
    feat_cols = [c for c in df_ml.columns if c not in drop and df_ml[c].dtype != object]
    X = df_ml[feat_cols].to_numpy(dtype=float)
    col_med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
    X = np.where(np.isfinite(X), X, col_med)
    X = StandardScaler().fit_transform(X)

    #  Default baseline 
    P_def    = mlib.crossvalprobs(DefClassifierProba(), X, y, cv=skfo, verbosity=False)
    rocx_def, rocy_def, auc_def, shannon_def, acc_def, pval_def = \
        mlib.roc_auc_shannon_acc_mcnemar(P_def[:, 1], y)
    rocstore = mlib.clssmetrics_2_store('Default', rocx_def, rocy_def, auc_def,
                                     acc_def, shannon_def, pval_def)
    print(f'\n  Default: Acc={acc_def:.4f}  AUC={auc_def:.4f}')

    #  Classifier grids 
    minC, maxC   = 1e-6, 50
    mingam, maxgam = 1e-2, 10
    svc_grid_full = {
        'C':     np.linspace(minC, maxC, 11).tolist(),
        'gamma': ['auto', 'scale'] + np.linspace(mingam, maxgam, 11).tolist(),
    }
    mlpc_grid = {
        'hidden_layer_sizes': [(12,), (25,), (50,), (75,), (100,), (10, 10,)],
        'alpha':              np.logspace(-4, 2, 7).tolist(),
    }
    minval, maxval = 1e-25, 1e25
    gpc_grid = {'kernel': [
        RBF(length_scale_bounds=(minval, maxval)),
        Matern(length_scale_bounds=(minval, maxval), nu=0.5),
        Matern(length_scale_bounds=(minval, maxval), nu=1.5),
        Matern(length_scale_bounds=(minval, maxval), nu=2.5),
    ]}

    classifiers = {
        'SVC':  GSCV(SVC(probability=True),                                    svc_grid_full, n_jobs=-1, cv=skfi),
        'MLPC': GSCV(MLPC(activation='tanh', solver='lbfgs', max_iter=200000), mlpc_grid,     n_jobs=-1, cv=skfi),
        'GPC':  GSCV(GPC(),                                                    gpc_grid,      n_jobs=-1, cv=skfi),
        'RFC':  GSCV(RFC(),                                                    rfc_grid,      n_jobs=-1, cv=skfi),
    }

    results = {}
    for clf_name, gs in classifiers.items():
        print(f'\n  --- {clf_name} ---')
        P = mlib.crossvalprobs(gs, X, y, cv=skfo, verbosity=False)
        rocx, rocy, auc_val, shannon, acc, pval = mlib.roc_auc_shannon_acc_mcnemar(P[:, 1], y)
        print(f'  AUC={auc_val:.4f}  Acc={acc:.4f}  Shannon={shannon:.4f}  p={pval:.4e}')
        rocstore = mlib.clssmetrics_2_store(clf_name, rocx, rocy, auc_val, acc, shannon, pval, rocstore)
        results[clf_name] = (rocx, rocy, auc_val, acc, shannon, pval, P)

    #  ROC plot 
    clf_colors = {
        'Default': 'gray',
        'SVC':     '#C00000',
        'MLPC':    '#ED7D31',
        'GPC':     '#2E75B6',
        'RFC':     '#70AD47',
    }
    fig, ax = plt.subplots(figsize=(7, 6))
    # default first (dashed)
    #ax.plot(rocx_def, rocy_def, color='gray', lw=1.5, linestyle=':',
    #        label=f'Default (AUC={auc_def:.3f}, Acc={acc_def:.3f})')
    for clf_name, (rocx, rocy, auc_val, acc, _, _, _) in results.items():
        ax.plot(rocx, rocy, color=clf_colors[clf_name], lw=2,
                label=f'{clf_name} (AUC={auc_val:.3f}, Acc={acc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{figures_dir}/{results_tag}_roc.png', dpi=150, bbox_inches='tight')
    plt.show()

    return results, rocstore, le, X, feat_cols, y




    
########################################################################################
# 4. Feature Importance
########################################################################################

def get_feature_importance(X, y_enc, cls, feat_cols, top_n=15):
    """
    Compute per-class feature importance using:
      - RFC (gini / entropy / log_loss) fitted on full data
      - SVC per-feature nested CV: acc, auc, shannon, mcnemar
      # GPC (Bayes log-odds) commented out — too slow for large datasets

    Returns dict: class_name -> DataFrame with importance scores per feature.
    """
    from sklearn.svm import SVC
    from sklearn.gaussian_process import GaussianProcessClassifier as GPC
    from sklearn.gaussian_process.kernels import RBF

    fi_all   = {}
    in_ones  = np.ones((X.shape[0], 1))
    classes_to_run = [cls[0]] if len(cls) == 2 else cls

    for class_name in classes_to_run:
        y_ovr = (y_enc == list(cls).index(class_name)).astype(int)

        #  RFC importances 
        print(f'  RFC [{class_name}] gini')
        gs_g = GSCV(RFC(), {**rfc_grid, 'criterion': ['gini']},
                    n_jobs=-1, cv=skfi).fit(X, y_ovr)
        print(f'  RFC [{class_name}] entropy')
        gs_e = GSCV(RFC(), {**rfc_grid, 'criterion': ['entropy']},
                    n_jobs=-1, cv=skfi).fit(X, y_ovr)
        print(f'  RFC [{class_name}] log_loss')
        gs_l = GSCV(RFC(), {**rfc_grid, 'criterion': ['log_loss']},
                    n_jobs=-1, cv=skfi).fit(X, y_ovr)

        #  GPC Bayes log-odds
        minval, maxval = 1e-150, 1e150
        gpcmdl = GPC(kernel=RBF(length_scale_bounds=(minval, maxval)))
        gpcmdl.fit(in_ones, y_ovr)
        null_lmlh = gpcmdl.log_marginal_likelihood_value_
        alt_lmlhs = []
        for cdx in range(X.shape[1]):
            gpcmdl = GPC(kernel=RBF(length_scale_bounds=(minval, maxval)))
            gpcmdl.fit(np.concatenate((in_ones, X[:, [cdx]]), axis=1), y_ovr)
            alt_lmlhs.append(gpcmdl.log_marginal_likelihood_value_)
        bayes_fctrs = (np.array(alt_lmlhs) - null_lmlh).tolist()

        #  SVC per-feature 
        print(f'  SVC [{class_name}] per feature')
        minC, maxC   = 1e-6, 50
        mingam, maxgam = 1e-2, 10
        svcgrid = {
            'C':     np.linspace(minC, maxC, 7).tolist(),
            'gamma': ['auto', 'scale'] + np.linspace(mingam, maxgam, 5).tolist(),
        }
        svc_acc, svc_auc, svc_shannon = [], [], []
        for cdx in range(X.shape[1]):
            print(f'    feature {cdx+1}/{X.shape[1]}', end='\r')
            gssvc = GSCV(SVC(probability=True), svcgrid, n_jobs=-1, cv=skfi)
            Xcr   = np.concatenate((in_ones, X[:, [cdx]]), axis=1)
            P     = mlib.crossvalprobs(gssvc, Xcr, y_ovr, cv=skfo, verbosity=False)
            _, _, auc_v, shannon_v, acc_v, _ = \
                mlib.roc_auc_shannon_acc_mcnemar(P[:, 1], y_ovr)
            svc_acc.append(acc_v)
            svc_auc.append(auc_v)
            svc_shannon.append(shannon_v)
        print()

        df_fi = pd.DataFrame({
            'names':                  feat_cols,
            'RFC_gini_importance':    gs_g.best_estimator_.feature_importances_.tolist(),
            'RFC_entropy_importance': gs_e.best_estimator_.feature_importances_.tolist(),
            'RFC_logloss_importance': gs_l.best_estimator_.feature_importances_.tolist(),
            'Bayes_logodds':          bayes_fctrs,
            'SVC_acc':                svc_acc,
            'SVC_auc':                svc_auc,
            'SVC_Shannon':            svc_shannon
        })
        fi_all[class_name] = df_fi
        top5 = mlib.vals2sharedrank(df_fi, valcols=active_valcols).head(5)['names'].tolist()
        print(f'  {class_name} top 5: {top5}')

    return fi_all


def plot_fi(fi_all, title, figures_dir, results_tag, top_n=15, name_map=None):
    """Plot stacked relative feature importance bar chart per class."""
    for class_name, dfrm in fi_all.items():
        normdfrm = mlib.vals2sharedrank(dfrm, valcols=active_valcols)
        normdfrm = normdfrm.head(top_n)
        normdfrm.set_index('names', drop=True, inplace=True)
        normdfrm = normdfrm.clip(lower=0)
        if name_map is not None:
            normdfrm.rename(index=name_map, inplace=True)
        normdfrm.rename(columns=METRIC_LABELS, inplace=True)
        normdfrm.plot.bar(stacked=True, figsize=(6.9, 4.0))
        plt.xticks(rotation=40, ha='right')
        plt.ylabel('Aggregated importance score', fontweight='bold')
        plt.xlabel('PPI interface features', fontweight='bold')
        plt.ylim(0, 0.5)
        plt.tight_layout()
        fname = f'{results_tag}_{class_name.lower().replace(" ", "_").replace("-", "_")}'
        plt.savefig(f'{figures_dir}/{fname}_feature_importance.pdf', dpi=300, bbox_inches='tight')
        plt.show()
        print(f'Saved: {fname}_feature_importance.pdf')

########################################################################################
# 5. Feature Stability (repeated runs)
########################################################################################
def feature_stability_runs(X, y_true, le_classes, feat_cols, figures_dir, tag, n_runs=10):
    """
    Repeat get_feature_importance n_runs times (suppressing output) and
    plot/print which features consistently appear in the top-15.

    Returns dict: class_name -> stability DataFrame
    """
    top_counts  = {cls: Counter() for cls in le_classes}
    stability_dfs = {}

    for run in range(n_runs):
        print(f'Run {run+1}/{n_runs}', end='\r')
        with open(os.devnull, 'w') as devnull:
            old_stdout = sys.stdout
            sys.stdout = devnull
            fi = get_feature_importance(X, y_true, le_classes, feat_cols)
            sys.stdout = old_stdout
        for class_name, dfrm in fi.items():
            top15 = mlib.vals2sharedrank(dfrm, valcols=active_valcols).head(15)['names'].tolist()
            top_counts[class_name].update(top15)

    print(f'\nFeature stability (top-15 counts out of {n_runs} runs):')
    for class_name, counter in top_counts.items():
        df_stab = pd.DataFrame(counter.most_common(15), columns=['feature', 'count'])
        df_stab['count'] = df_stab['count'].astype(int)
        df_stab['stability_%'] = (df_stab['count'] / n_runs * 100).round(1)
        stability_dfs[class_name] = df_stab
        print(f'\n  {class_name}:')
        print(df_stab.to_string(index=False))

    mapdict = mlib.ftrnam2accronym()
    fig, axes = plt.subplots(1, len(top_counts), figsize=(6 * len(top_counts), 5))
    if len(top_counts) == 1:
        axes = [axes]
    for ax, (class_name, counter) in zip(axes, top_counts.items()):
        df_plot = pd.DataFrame(counter.most_common(15), columns=['feature', 'count'])
        df_plot['feature'] = df_plot['feature'].map(lambda x: mapdict.get(x, x))
        df_plot = df_plot.sort_values('count')
        ax.barh(df_plot['feature'], df_plot['count'], color=COL.get(class_name, '#888888'))
        ax.axvline(n_runs * 0.5, color='red', linestyle='--', lw=1, label='50% threshold')
        ax.set_xlabel(f'Times in top-15 (/{n_runs} runs)', fontsize=10)
        ax.set_title(class_name, fontsize=11, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis='x')

    plt.suptitle(f'Feature Importance Stability — {n_runs} runs', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{figures_dir}/{tag}_feature_stability.png', dpi=150, bbox_inches='tight')
    plt.show()

    return stability_dfs


########################################################################################
# 6. SHAP Analysis
########################################################################################
def plot_shap(X, y_true, le_classes, feat_cols, figures_dir, tag, T=None):
    """
    Train a tuned RF on full data and plot per-class SHAP beeswarm + bar charts.
    """
    import shap
    label_str = f' (t={T:.2f})' if T is not None else ''

    print('Tuning RF for SHAP analysis...')
    gs = GSCV(RFC(), rfc_grid, cv=skfi, scoring='accuracy', n_jobs=-1)
    gs.fit(X, y_true)
    rf_shap = gs.best_estimator_
    print(f'Best RFC params: {gs.best_params_}')
    print(f'Best CV acc: {gs.best_score_:.3f}')

    print('Computing SHAP values (TreeExplainer)...')
    explainer   = shap.TreeExplainer(rf_shap)
    shap_values = explainer.shap_values(X)  # [n_samples, n_features, n_classes]

    for i, cls in enumerate(le_classes):
        for plot_type in ('dot', 'bar'):
            shap.summary_plot(
                shap_values[:, :, i], X,
                feature_names=feat_cols,
                max_display=15,
                show=False,
                plot_type=plot_type,
            )
            kind  = 'beeswarm' if plot_type == 'dot' else 'bar'
            ttl   = f'SHAP {"Importance — " if plot_type == "bar" else "— "}{cls}{label_str}'
            plt.title(ttl, fontsize=13, fontweight='bold')
            plt.tight_layout()
            fname = f'{tag}_shap_{kind}_{cls.lower().replace("-", "_")}.png'
            plt.savefig(f'{figures_dir}/{fname}', dpi=150, bbox_inches='tight')
            plt.show()

######################################################################################### 
# pca space and kpca space plotting
########################################################################################
def plot_pca_kpca(df_labels, label_col, title, figures_dir, tag, T=0.90):
    """
    PCA + KernelPCA (RBF) on df_agg features, colored by label_col.
    df_labels must have [ExpID, label_col].
    """
    from sklearn.decomposition import PCA, KernelPCA

    df_ml = df_labels.merge(df_agg, on='ExpID', how='inner')
    drop  = [c for c in DROP_COLS + [label_col] if c in df_ml.columns]
    X     = df_ml.drop(columns=drop).select_dtypes(include=[np.number]).to_numpy(dtype=float)
    col_med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
    X     = np.where(np.isfinite(X), X, col_med)
    X     = StandardScaler().fit_transform(X)
    labels = df_ml[label_col].values

    # PCA — find elbow
    pca_full = PCA().fit(X)
    cumvar   = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp   = np.searchsorted(cumvar, 0.80) + 1  # dims explaining 80% variance

    pca  = PCA(n_components=2).fit_transform(X)
    kpca = KernelPCA(n_components=2, kernel='rbf').fit_transform(X)

    unique_labels = sorted(set(labels))
    colors = [COL.get(l, '#888888') for l in unique_labels]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(title, fontsize=13, fontweight='bold')

    # Panel 1: scree / cumvar
    axes[0].plot(range(1, len(cumvar)+1), cumvar, marker='o', lw=2, color='steelblue')
    axes[0].axvline(n_comp, color='red', linestyle='--', lw=1.5, label=f'{n_comp} dims → 80% var')
    axes[0].axhline(0.80,   color='gray', linestyle=':', lw=1)
    axes[0].set_xlabel('PC', fontsize=11); axes[0].set_ylabel('Cumulative variance', fontsize=11)
    axes[0].set_title('PCA scree', fontsize=11); axes[0].legend(fontsize=9); axes[0].grid(alpha=0.3)

    # Panel 2: PCA scatter
    for lbl, col in zip(unique_labels, colors):
        mask = labels == lbl
        axes[1].scatter(pca[mask,0], pca[mask,1], c=col, label=lbl, alpha=0.6, s=20)
    axes[1].set_xlabel('PC1', fontsize=11); axes[1].set_ylabel('PC2', fontsize=11)
    axes[1].set_title('PCA', fontsize=11); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    # Panel 3: KernelPCA scatter
    for lbl, col in zip(unique_labels, colors):
        mask = labels == lbl
        axes[2].scatter(kpca[mask,0], kpca[mask,1], c=col, label=lbl, alpha=0.6, s=20)
    axes[2].set_xlabel('KPCA 1', fontsize=11); axes[2].set_ylabel('KPCA 2', fontsize=11)
    axes[2].set_title('Kernel PCA (RBF)', fontsize=11); axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    if figures_dir:
        plt.savefig(f'{figures_dir}/{tag}_pca_kpca.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f'n_components for 80% variance: {n_comp}')


########################################################################################
# pca space and kpca space plotting, seperated figures
########################################################################################
from sklearn.decomposition import PCA, KernelPCA
from sklearn.preprocessing import StandardScaler

def plot_kpca_separate(df_labels, label_col, title, figures_dir, tag):
    """Plot PCA scree, PCA scatter, and KPCA scatter as separate figures."""
    df_ml = df_labels.merge(df_agg, on='ExpID', how='inner')
    drop  = [c for c in DROP_COLS + [label_col] if c in df_ml.columns]
    X     = df_ml.drop(columns=drop).select_dtypes(include=[np.number]).to_numpy(dtype=float)
    col_med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
    X     = np.where(np.isfinite(X), X, col_med)
    X     = StandardScaler().fit_transform(X)
    labels = df_ml[label_col].values
    unique_labels = sorted(set(labels))
    colors = [COL.get(l, '#888888') for l in unique_labels]

    # PCA
    pca_full = PCA().fit(X)
    cumvar   = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp   = np.searchsorted(cumvar, 0.80) + 1
    pca_2d   = PCA(n_components=2).fit_transform(X)
    kpca_2d  = KernelPCA(n_components=2, kernel='rbf').fit_transform(X)

    # Fig 1: scree
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(range(1, len(cumvar)+1), cumvar, marker='o', lw=2, color='#2E75B6', markersize=3)
    ax.axvline(n_comp, color='#C00000', linestyle='--', lw=1.5, label=f'{n_comp} PCs → 80% var')
    ax.axhline(0.80, color='gray', linestyle=':', lw=1)
    ax.set_xlabel('Principal Component', fontsize=11)
    ax.set_ylabel('Cumulative Variance', fontsize=11)
    ax.set_title(f'PCA Scree — {title}', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{figures_dir}/{tag}_scree.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Fig 2: PCA scatter
    fig, ax = plt.subplots(figsize=(6, 5))
    for lbl, col in zip(unique_labels, colors):
        mask = labels == lbl
        ax.scatter(pca_2d[mask,0], pca_2d[mask,1], c=col, label=lbl, alpha=0.6, s=20)
    ax.set_xlabel('PC1', fontsize=11); ax.set_ylabel('PC2', fontsize=11)
    ax.set_title(f'PCA — {title}', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{figures_dir}/{tag}_pca.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Fig 3: KPCA scatter
    fig, ax = plt.subplots(figsize=(6, 5))
    for lbl, col in zip(unique_labels, colors):
        mask = labels == lbl
        ax.scatter(kpca_2d[mask,0], kpca_2d[mask,1], c=col, label=lbl, alpha=0.6, s=20)
    ax.set_xlabel('KPCA 1', fontsize=11); ax.set_ylabel('KPCA 2', fontsize=11)
    ax.set_title(f'Kernel PCA — {title}', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{figures_dir}/{tag}_kpca.png', dpi=300, bbox_inches='tight')
    plt.show()

    print(f'Saved: {tag}_scree, {tag}_pca, {tag}_kpca')














    