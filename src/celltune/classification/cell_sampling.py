import pandas as pd

def sample_indices(group, n=1):
    sampled = group.sample(n=min(n, len(group))) if len(group) > 0 else pd.Series([], dtype='int64')
    return pd.Series(sampled, index=sampled.index)

def balance_fov(df_cellTable_info_copy, cells_per_fov, balance_fov_cells):
	# calculate fraction of disagreement cells in every fov
	grouped_fov = df_cellTable_info_copy.groupby('fov', group_keys=False).agg(total_count=('idx', 'count'), selected_count=('selected', 'sum'))
	grouped_fov['fraction'] = grouped_fov['selected_count']/grouped_fov['total_count']
	grouped_fov = grouped_fov.sort_values('fraction', ascending=False)
	filtered_df = df_cellTable_info_copy[df_cellTable_info_copy['canLabel'] & df_cellTable_info_copy['selected']].copy()
	filtered_df.loc[:, 'fov'] = pd.Categorical(filtered_df['fov'], categories=grouped_fov.index, ordered=True)
	sorted_fov_filtered_df = filtered_df.sort_values('fov') #sort by fov, so first fovs will be those with highest disagreement rate
	sampled_fov_all = (sorted_fov_filtered_df.groupby('fov', observed=False, group_keys=False)['idx'].apply(sample_indices, cells_per_fov).reset_index(level=0, drop=True))
	sampled_fov_idx = sampled_fov_all.head(balance_fov_cells)
	df_cellTable_info_copy.loc[sampled_fov_idx,'canLabel'] = False

	return sampled_fov_idx#, df_cellTable_info_copy

def balance_celltype(df_cellTable_info_copy, pred1, pred2, cells_per_type, balance_type_cells):
	# CellType disagreement
	df_cellTable_info_copy['pred1'] = pred1
	df_cellTable_info_copy['pred2'] = pred2
	grouped_pred1 = df_cellTable_info_copy.groupby('pred1', group_keys=False).agg(total_count=('idx', 'count'), selected_count=('selected', 'sum'))
	grouped_pred2 = df_cellTable_info_copy.groupby('pred2', group_keys=False).agg(total_count=('idx', 'count'), selected_count=('selected', 'sum'))
	grouped_ct = grouped_pred1.merge(grouped_pred2, left_index=True, right_index=True, how='outer', suffixes=('_pred1', '_pred2'))
	grouped_ct.fillna(0, inplace=True)
	grouped_ct['selected_combined'] = grouped_ct['selected_count_pred1'] + grouped_ct['selected_count_pred2']
	grouped_ct['total_combined'] = (grouped_ct['total_count_pred1']/2 + grouped_ct['total_count_pred2']/2 + grouped_ct['selected_combined']/2).astype('int64')
	grouped_ct['fraction'] = grouped_ct['selected_combined'] / grouped_ct['total_combined']
	grouped_ct = grouped_ct.sort_values('fraction', ascending=False)
	grouped_ct.index.name = 'class'
	
	filtered_df_ct = df_cellTable_info_copy[(df_cellTable_info_copy['pred1'] != df_cellTable_info_copy['pred2']) & (df_cellTable_info_copy['canLabel'])] # & ~(df_cellTable_info_copy['idx'].isin(sampled_fov_idx))]
	
	# Duplicate the DataFrame, one for each pred column and rename column
	df_pred1 = filtered_df_ct.copy().rename(columns={'pred1': 'pred'}, inplace=False).drop(columns='pred2', inplace=False)
	df_pred2 = filtered_df_ct.copy().rename(columns={'pred2': 'pred'}, inplace=False).drop(columns='pred1', inplace=False)
	
	# Concatenate the two DataFrames, then sort by pred
	concatenated_filtered_df_ct = pd.concat([df_pred1, df_pred2], ignore_index=True)
	concatenated_filtered_df_ct['pred'] = pd.Categorical(concatenated_filtered_df_ct['pred'], categories=grouped_ct.index, ordered=True)
	sorted_concatenated_filtered_df_ct = concatenated_filtered_df_ct.sort_values('pred')
	
	sampled_ct_all = (sorted_concatenated_filtered_df_ct.groupby('pred', observed=False, group_keys=False)['idx'].apply(sample_indices, cells_per_type).reset_index(level=0, drop=True))
	sampled_ct_idx = sampled_ct_all.drop_duplicates().head(balance_type_cells)
	df_cellTable_info_copy.loc[sampled_ct_idx,'canLabel'] = False

	return sampled_ct_idx, grouped_ct, concatenated_filtered_df_ct

def balance_celltype_rare(grouped_ct, concatenated_filtered_df_ct, sampled_ct_idx, df_cellTable_info_copy,cells_per_type, rare_type_cells):
	# CellType frequency (rare cell types)
	grouped_raretype = grouped_ct.sort_values('total_combined', ascending=True)
	concatenated_filtered_df_ct_rare = concatenated_filtered_df_ct.copy()
	concatenated_filtered_df_ct_rare = concatenated_filtered_df_ct_rare[~concatenated_filtered_df_ct_rare['idx'].isin(sampled_ct_idx)]
	concatenated_filtered_df_ct_rare['pred'] = pd.Categorical(concatenated_filtered_df_ct_rare['pred'], categories=grouped_raretype.index, ordered=True)
	sorted_concatenated_filtered_df_ct_rare = concatenated_filtered_df_ct_rare.sort_values('pred')
	
	sampled_ct_rare_all = (sorted_concatenated_filtered_df_ct_rare.groupby('pred', observed=False, group_keys=False)['idx'].apply(sample_indices, cells_per_type).reset_index(level=0, drop=True))
	sampled_ct_rare_idx = sampled_ct_rare_all.drop_duplicates().head(rare_type_cells)
	df_cellTable_info_copy.loc[sampled_ct_rare_idx,'canLabel'] = False

	return sampled_ct_rare_idx

def select_preferred_ct_confusions(pred1, pred2, df_cellTable_info_copy, confusions, celltypes, cells_per_preferred, preferred_cells):
	df_cellTable_info_copy['type'] = pd.Series(dtype='object') 
	pred1 = pred1.reset_index(drop=True)
	pred2 = pred2.reset_index(drop=True)
	for c in confusions:
		confusion = c.split(':')
		df_cellTable_info_copy.loc[(((pred1 == confusion[0]) & (pred2 == confusion[1])) | 
							  ((pred1 == confusion[1]) & (pred2 == confusion[0]))),'type'] = c
    
	for t in celltypes:
		df_cellTable_info_copy.loc[((pred1 == t) | (pred2 == t)),'type'] = t

	preferred_ct_confusions_filtered = df_cellTable_info_copy[~df_cellTable_info_copy['type'].isna() & df_cellTable_info_copy['canLabel'] & df_cellTable_info_copy['selected']]
	sampled_prefered_ct_confusions = preferred_ct_confusions_filtered.groupby('type', observed=False, group_keys = False)['idx'].apply(sample_indices, cells_per_preferred).reset_index(level=0, drop=True)
	sampled_preferred_idx = sampled_prefered_ct_confusions.drop_duplicates().head(preferred_cells)
	df_cellTable_info_copy.loc[sampled_preferred_idx,'canLabel'] = False

	return sampled_preferred_idx

def balanceSelectCells(df_cellTable_info, idx_diff, cells_reviewed, pred1, pred2, preferred_confusions, preferred_types, n_cells=256, balance_fov_cells=84, 
					   cells_per_fov=14, balance_type_cells=112, cells_per_type=16, rare_type_cells=60, cells_per_rare=10, cells_per_preferred = 8, preferred_cells = 40):
	df_cellTable_info_copy = df_cellTable_info.copy()
	# identify the disagreement idxs in the cell table
	df_cellTable_info_copy['selected'] = df_cellTable_info_copy['idx'].isin(idx_diff)
	df_cellTable_info_copy['canLabel'] = cells_reviewed == False
	
	sampled_fov_idx = balance_fov(df_cellTable_info_copy, cells_per_fov, balance_fov_cells)
	sampled_ct_idx, grouped_ct, concatenated_filtered_df_ct = balance_celltype(df_cellTable_info_copy, pred1, pred2, cells_per_type, balance_type_cells)#, sampled_fov_idx) # cells per type vs cells per rare
	sampled_ct_rare_idx = balance_celltype_rare(grouped_ct, concatenated_filtered_df_ct, sampled_ct_idx, df_cellTable_info_copy, cells_per_rare, rare_type_cells)
	sampled_preferred_idx = select_preferred_ct_confusions(pred1, pred2, df_cellTable_info_copy, preferred_confusions, preferred_types, cells_per_preferred, preferred_cells)
	
	# Randomized cells (only are added if n_cells > balance_fov_cells + balance_type_cells + rare_type_cells + preferred_type_cells)
	randomized_idx = df_cellTable_info_copy['idx'][df_cellTable_info_copy['canLabel'] & df_cellTable_info_copy['selected']].copy().sample(frac=1)
	df_cellTable_info_copy.loc[randomized_idx, 'canLabel'] = False

	concat_sampled_idx = pd.concat([sampled_fov_idx, sampled_ct_idx, sampled_ct_rare_idx, sampled_preferred_idx, randomized_idx], ignore_index=True).head(n_cells)
	df_cellTable_info_copy.loc[randomized_idx.values, 'canLabel'] = False
	return concat_sampled_idx

def get_disagreements(pred1, pred2,):
	idx_diff = pred1[pred1['class'] != pred2['class']].index.tolist()
	return idx_diff

def selectCells(cells_reviewed, n_cells, method, idx_diff, pred1, pred2, df_cellTable_info, preferred_confusions, preferred_types):
	if method == "balance":
		sampled_cells = balanceSelectCells(df_cellTable_info, idx_diff, cells_reviewed, pred1, pred2, preferred_confusions, preferred_types, n_cells)
	elif method == "random":
		if n_cells < cells_reviewed.shape[0]:
			sampled_cells = cells_reviewed.sample(n_cells)
		else:
			sampled_cells = cells_reviewed
	else: # sample in order
		sampled_cells = cells_reviewed.head(n_cells)
	return sampled_cells


def sampling(pred1,pred2,cellTable, cells_reviewed, preferred_confusions, preferred_types):

	cellTable_info = cellTable[['fov', 'cellID']].copy()
	cellTable_info['idx'] = range(0, len(cells_reviewed)) 

	idx_diff = get_disagreements(pred1, pred2)
	sampled_cells = selectCells(cells_reviewed, 256, 'balance', idx_diff, pred1["class"], pred2["class"], cellTable_info, preferred_confusions, preferred_types)

	return sampled_cells