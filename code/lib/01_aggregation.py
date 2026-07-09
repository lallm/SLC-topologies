#### 01_aggregation.py
#### Aggregates residue-level and contact-level features per PPI complex.
#### Reads:  data/mlDIA_PPI.csv
####         data/mlDIA_AA_residue_properties.csv
####         data/mlDIA_Contacts_T4.csv
#### Writes: aggregation_tabular/aggregated_features_RAW_untransformed.csv
####
#### Run from repo root: python code/01_aggregation.py
#### or from a notebook: %run code/01_aggregation.py

import numpy as np
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR   = os.path.join(BASE_DIR, 'data')
OUT_DIR    = os.path.join(BASE_DIR, 'aggregation_tabular')
os.makedirs(OUT_DIR, exist_ok=True)

PSEUDOCOUNT  = 1.5
SUM_SMOOTHING = 3
FREQ_THRESHOLD = 0.30


#### Helper: RMSD from centroid
def calculate_rmsd_from_centroid(group, coord_prefix):
    coord_cols = [f'{coord_prefix}_CoordinateX', f'{coord_prefix}_CoordinateY', f'{coord_prefix}_CoordinateZ']
    valid = group.dropna(subset=coord_cols)
    if not all(c in group.columns for c in coord_cols) or valid.empty:
        return np.nan
    coords   = valid[coord_cols].values
    centroid = np.mean(coords, axis=0)
    return np.sqrt(np.mean(np.sum((coords - centroid)**2, axis=1)))


#### Helper: planarity RMSD via SVD
def calculate_rmsd_to_best_fit_plane(group, coord_prefix):
    coord_cols = [f'{coord_prefix}_CoordinateX', f'{coord_prefix}_CoordinateY', f'{coord_prefix}_CoordinateZ']
    valid = group.dropna(subset=coord_cols)
    if not all(c in group.columns for c in coord_cols) or valid.shape[0] < 3:
        return np.nan
    coords   = valid[coord_cols].values
    centroid = np.mean(coords, axis=0)
    _, _, vh = np.linalg.svd(coords - centroid, full_matrices=False)
    normal   = vh[-1]
    distances = np.abs(np.dot(coords - centroid, normal))
    return np.sqrt(np.mean(distances**2))


#### Helper: smoothed proportions
def calculate_proportions(df, group_col, prefix):
    counts       = df.groupby(['ExpID', group_col]).size().unstack(fill_value=0)
    counts_pseudo = counts + PSEUDOCOUNT
    denominator  = counts.sum(axis=1) + SUM_SMOOTHING
    proportions  = counts_pseudo.div(denominator, axis=0).add_prefix(prefix)
    return proportions.reset_index()


#### Step 1: Read data
print('## Step 1: Reading data')
df_ppi      = pd.read_csv(os.path.join(DATA_DIR, 'mlDIA_PPI.csv'))
df_residues = pd.read_csv(os.path.join(DATA_DIR, 'mlDIA_AA_residue_properties.csv'))
df_contacts = pd.read_csv(os.path.join(DATA_DIR, 'mlDIA_Contacts_T4.csv'))
print(f'  PPI:      {df_ppi.shape}')
print(f'  Residues: {df_residues.shape}')
print(f'  Contacts: {df_contacts.shape}')

#### Filter to ExpIDs with at least one interface residue
expids_with_iface = df_residues[df_residues['MD_is_interface'] == True]['ExpID'].unique()
df_ppi      = df_ppi[df_ppi['ExpID'].isin(expids_with_iface)].copy()
df_residues = df_residues[df_residues['ExpID'].isin(expids_with_iface)].copy()
df_contacts = df_contacts[df_contacts['ExpID'].isin(expids_with_iface)].copy()
print(f'  Filtered to {len(expids_with_iface)} ExpIDs with interface residues')

#### Filter to ExpIDs with at least MIN_INTERFACE_LENGTH interface residues
#### (matches ppi_utils.build_coverage_table()'s min_iface=10 default)
MIN_INTERFACE_LENGTH = 10
iface_sizes = df_residues[df_residues['MD_is_interface'] == True].groupby('ExpID').size()
too_small = iface_sizes[iface_sizes < MIN_INTERFACE_LENGTH].index.tolist()
if too_small:
    print(f'  Excluding {len(too_small)} complexes with Interface_Length < {MIN_INTERFACE_LENGTH}: {too_small}')
    keep_ids           = iface_sizes[iface_sizes >= MIN_INTERFACE_LENGTH].index
    df_ppi              = df_ppi[df_ppi['ExpID'].isin(keep_ids)].copy()
    df_residues          = df_residues[df_residues['ExpID'].isin(keep_ids)].copy()
    df_contacts          = df_contacts[df_contacts['ExpID'].isin(keep_ids)].copy()
    expids_with_iface   = keep_ids.tolist()
print(f'  Filtered to {len(expids_with_iface)} ExpIDs with Interface_Length >= {MIN_INTERFACE_LENGTH}')



#### Step 2: Aggregate residue-level features (T3)
print('\n## Step 2: Aggregating residue-level features')
df_iface = df_residues[df_residues['MD_is_interface'] == True].copy()
print(f'  Interface residues: {len(df_iface)}')

chem_feats   = ['MD_MMGBSA_VdW', 'MD_MMGBSA_Elec', 'MD_MMGBSA_PolarSolv', 'MD_MMGBSA_NonPolarSolv', 'MD_RMSF']
agg_mean     = df_iface.groupby('ExpID')[chem_feats].mean().add_suffix('_mean')
agg_sum      = df_iface.groupby('ExpID')[chem_feats].sum().add_suffix('_sum')
agg_mmgbsa_total = df_iface.groupby('ExpID')['MD_MMGBSA_total'].mean().rename('MD_MMGBSA_total') if 'MD_MMGBSA_total' in df_iface.columns else None
agg_mmgbsa_std   = df_iface.groupby('ExpID')['MD_MMGBSA_total'].std().rename('MD_MMGBSA_Std_Dev') if 'MD_MMGBSA_total' in df_iface.columns else None

agg_rmsd_ca  = df_iface.groupby('ExpID').apply(lambda g: calculate_rmsd_from_centroid(g, 'MD_CA'), include_groups=False).reset_index(name='Coords_RMSD_from_Centroid_CA')
agg_plan_ca  = df_iface.groupby('ExpID').apply(lambda g: calculate_rmsd_to_best_fit_plane(g, 'MD_CA'), include_groups=False).reset_index(name='Planarity_RMSD_CA')
agg_rmsd_com = df_iface.groupby('ExpID').apply(lambda g: calculate_rmsd_from_centroid(g, 'MD_COM'), include_groups=False).reset_index(name='Coords_RMSD_from_Centroid_COM')
agg_plan_com = df_iface.groupby('ExpID').apply(lambda g: calculate_rmsd_to_best_fit_plane(g, 'MD_COM'), include_groups=False).reset_index(name='Planarity_RMSD_COM')

rescode_prop    = calculate_proportions(df_iface, 'ResCode', 'Prop_ResCode_')
aatype_prop     = calculate_proportions(df_iface, 'AminoAcidType', 'Prop_AminoAcidType_')
#ss_prop         = calculate_proportions(df_iface, 'MD_Sec_Structure', 'Prop_MD_SS_')

ss_class_map = {'H':'He', 'G':'He', 'I':'He',
                 'E':'Be',
                 'B':'Co', 'T':'Co', 'S':'Co', 'C':'Co'}
df_iface['MD_SS_Class'] = df_iface['MD_Sec_Structure'].map(ss_class_map)
ss_prop = calculate_proportions(df_iface, 'MD_SS_Class', 'Prop_MD_SS_')


#### Consolidate secondary structure into 3 classes
#ss_prop['Prop_MD_SS_He'] = ss_prop[[c for c in ['Prop_MD_SS_H', 'Prop_MD_SS_G', 'Prop_MD_SS_I'] if c in ss_prop]].sum(axis=1)
#ss_prop['Prop_MD_SS_Be'] = ss_prop[[c for c in ['Prop_MD_SS_E'] if c in ss_prop]].sum(axis=1)
#ss_prop['Prop_MD_SS_Co'] = ss_prop[[c for c in ['Prop_MD_SS_B', 'Prop_MD_SS_T', 'Prop_MD_SS_S', 'Prop_MD_SS_C'] if c in ss_prop]].sum(axis=1)
#ss_prop.drop(columns=[c for c in ['Prop_MD_SS_H','Prop_MD_SS_G','Prop_MD_SS_I','Prop_MD_SS_E','Prop_MD_SS_B','Prop_MD_SS_T','Prop_MD_SS_S','Prop_MD_SS_C'] if c in ss_prop], inplace=True)

iface_frac   = df_residues.groupby('ExpID').agg(MD_Interface_Fraction=('MD_is_interface', 'mean')).reset_index()
iface_length = df_iface.groupby('ExpID').size().reset_index(name='Interface_Length')

#### Merge all T3 aggregations
dfs_t3 = [agg_mean, agg_sum, agg_rmsd_ca, agg_plan_ca, agg_rmsd_com, agg_plan_com,
           rescode_prop, aatype_prop, ss_prop, iface_frac, iface_length]
if agg_mmgbsa_total is not None:
    dfs_t3 += [agg_mmgbsa_total.reset_index(), agg_mmgbsa_std.reset_index()]

aggregated_T3 = dfs_t3[0] if 'ExpID' in dfs_t3[0].columns else dfs_t3[0].reset_index()
for df_m in dfs_t3[1:]:
    df_m2 = df_m if 'ExpID' in df_m.columns else df_m.reset_index()
    aggregated_T3 = pd.merge(aggregated_T3, df_m2, on='ExpID', how='outer')
print(f'  T3 aggregated shape: {aggregated_T3.shape}')


#### Step 3: Aggregate contact features (T4)
print('\n## Step 3: Aggregating contact features')
res_iface_flags = df_residues.set_index(['ExpID', 'ProtID', 'ResID'])['MD_is_interface']
df_contacts['is_iface_1'] = df_contacts.set_index(['ExpID', 'ProtIDA', 'ResIDA']).index.map(res_iface_flags).fillna(False)
df_contacts['is_iface_2'] = df_contacts.set_index(['ExpID', 'ProtIDB', 'ResIDB']).index.map(res_iface_flags).fillna(False)
df_both = df_contacts[(df_contacts['is_iface_1'] == True) & (df_contacts['is_iface_2'] == True)].copy()
df_both = df_both[df_both['Frequency'] > FREQ_THRESHOLD].copy()
print(f'  Contacts (freq>{FREQ_THRESHOLD}, both interface): {len(df_both)}')

contact_map = {
    'sb': 'sb', 'pc': 'pc', 'ps': 'ps', 'ts': 'ts', 'vdw': 'vdw',
    'hp': 'hb', 'hb': 'hb', 'hbbb': 'hb', 'hbsb': 'hb', 'hbss': 'hb',
    'wb': 'wb', 'wb2': 'wb'
}
df_both['ContactGroup'] = df_both['ContactType'].map(contact_map)
contact_counts = df_both.groupby(['ExpID', 'ContactGroup']).size().reset_index(name='Count')
agg_contacts   = contact_counts.pivot_table(index='ExpID', columns='ContactGroup', values='Count', fill_value=0).reset_index()
agg_contacts['TotalContactCount'] = agg_contacts.drop(columns='ExpID').sum(axis=1)

iface_len_t4 = df_residues[df_residues['MD_is_interface'] == True].groupby('ExpID').size().reset_index(name='InterfaceLength')
agg_contacts = agg_contacts.merge(iface_len_t4, on='ExpID', how='left')
agg_contacts['Contact_per_Interface'] = agg_contacts['TotalContactCount'] / agg_contacts['InterfaceLength']

for var in ['hb', 'pc', 'ps', 'sb', 'ts', 'vdw', 'wb']:
    if var in agg_contacts.columns:
        agg_contacts[f'Prop_{var}'] = (agg_contacts[var] + PSEUDOCOUNT) / (agg_contacts['InterfaceLength'] + SUM_SMOOTHING)
print(f'  T4 aggregated shape: {agg_contacts.shape}')


#### Step 4: Merge and save
print('\n## Step 4: Merging and saving')
aggregated = pd.merge(aggregated_T3, agg_contacts, on='ExpID', how='outer')
df_ppi['ExpID'] = df_ppi['ExpID'].astype(str)
aggregated['ExpID'] = aggregated['ExpID'].astype(str)
final = pd.merge(aggregated, df_ppi, on='ExpID', how='left')
final = final.dropna(subset=['Interface_Length'])
print(f'  Final shape: {final.shape}')

out_path = os.path.join(OUT_DIR, 'aggregated_features_RAW_untransformed.csv')
final.to_csv(out_path, index=False)
print(f'  Saved: {out_path}')
