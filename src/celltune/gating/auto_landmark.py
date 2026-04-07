import os
from typing import List
import pandas as pd
import numpy as np
import tqdm
from natsort import natsorted, ns

from celltune.utils.AST import FormulaTree


# Define thresholds for each mode
combined_thresholds = [
	(0.99, 0.10, 0.06, 40, 25, 10),
	(0.98, 0.10, 0.06, 40, 25, 10),
	(0.95, 0.10, 0.06, 40, 25, 10),
	(0.95, 0.10, 0.06, 35, 25, 10),
	(0.95, 0.15, 0.06, 35, 25, 10),
	(0.90, 0.10, 0.06, 40, 25, 10),
	(0.90, 0.15, 0.10, 35, 30, 15),
	(0.90, 0.15, 0.10, 30, 30, 15),
	(0.85, 0.15, 0.10, 35, 30, 15),
	(0.85, 0.15, 0.10, 30, 30, 15),
	(0.85, 0.20, 0.10, 30, 35, 15),
	(0.85, 0.20, 0.15, 30, 35, 15),
	(0.85, 0.20, 0.20, 25, 40, 20),
	(0.80, 0.20, 0.20, 25, 40, 20),
	(0.80, 0.20, 0.20, 15, 50, 25),
	(0.75, 0.25, 0.25, 15, 50, 40),
	(0.70, 0.30, 0.25, 15, 50, 40)
]

probability_thresholds = [
	(0.98, 0.08, 0.04),
	(0.98, 0.10, 0.04),
	(0.95, 0.08, 0.04),
	(0.95, 0.10, 0.06),
	(0.95, 0.12, 0.06),
	(0.90, 0.10, 0.06),
	(0.90, 0.12, 0.08),
	(0.90, 0.15, 0.08),
	(0.85, 0.15, 0.10),
	(0.85, 0.17, 0.12),
	(0.85, 0.20, 0.15),
	(0.80, 0.20, 0.15),
	(0.80, 0.22, 0.18),
	(0.75, 0.25, 0.20),
	(0.70, 0.30, 0.25)
]

intensity_thresholds = [
	(95, 30, 15),
	(90, 30, 15),
	(90, 32, 17),
	(85, 30, 15),
	(85, 32, 17),
	(80, 32, 17),
	(80, 35, 20),
	(75, 35, 20),
	(75, 37, 22),
	(70, 37, 22),
	(70, 40, 25),
	(65, 40, 25),
	(65, 42, 27),
	(62, 42, 27),
	(62, 45, 30),
	(60, 45, 30)
]


def convert_not_to_strict_not(auto_landmark_array: pd.DataFrame):
	# Iterate over each cell type (row)
	for i in auto_landmark_array.index:
		# Find markers with value 1 and 2 for the current cell type
		primary_1_i = auto_landmark_array.loc[i] == 1
		primary_2_i = auto_landmark_array.loc[i] == 2
		
		# Find other cell types that share the same primary_1_i markers
		types_1_i = auto_landmark_array.loc[:, primary_1_i].ge(0).all(axis=1)
		types_1_i = types_1_i[types_1_i].index.difference([i])
		
		# Find other cell types that share any of the primary_2_i markers
		if primary_2_i.any():
			types_2_i = auto_landmark_array.loc[:, primary_2_i].ge(0).any(axis=1)
			types_2_i = types_2_i[types_2_i].index.difference([i])
		else:
			types_2_i = types_1_i
		
		# Combine the two sets of cell types
		types_1_or_2_i = auto_landmark_array.loc[:, primary_1_i | primary_2_i].ge(1).any(axis=1)
		types_1_or_2_i = types_1_or_2_i[types_1_or_2_i].index.difference([i])
		
		types = types_1_i.intersection(types_2_i).union(types_1_or_2_i)
		# Iterate over the overlapping cell types
		for t in types:
			# Find markers that are 1 in t but -1 in i
			primary_1_t_missing = (auto_landmark_array.loc[t] == 1) & (auto_landmark_array.loc[i] < 0)
			# Find markers that are 2 in t but -1 in i
			primary_2_t_missing = (auto_landmark_array.loc[t] == 2) & (auto_landmark_array.loc[i] < 0)
			# Find markers that are 2 in t but >= 0 in i
			primary_2_t_found = (auto_landmark_array.loc[t] == 2) & (auto_landmark_array.loc[i] >= 0)
			
			# Apply the conversion rules
			if not primary_1_t_missing.any():  # No markers satisfy the condition
				auto_landmark_array.loc[i, primary_2_t_missing] = -3
			elif primary_1_t_missing.sum() == 1:  # Exactly one marker satisfies the condition
				if primary_2_t_found.any() or not primary_2_t_missing.any():
					auto_landmark_array.loc[i, primary_1_t_missing] = -3
	
	return auto_landmark_array



def parse_primary_marker(primary_marker, channel_list):

	formula = FormulaTree(channel_list)
	formula.update_expression(primary_marker)

	markers_dict = formula.categorize_operands()        
	return markers_dict

def format_class_col(landmark_rule_table: pd.DataFrame):
	class_col = 'class'
	if 'class' not in landmark_rule_table.columns:
		if 'CellType' in landmark_rule_table.columns:
			landmark_rule_table = landmark_rule_table.rename(columns={'CellType': 'class'})
		else:
			raise ValueError(f"Landmark rule table does not have a 'class' or 'CellType' column")
	return landmark_rule_table, class_col

def convert_rule_table_to_marker_table(landmark_rule_table: pd.DataFrame, channel_list: List[str]):
	# Initialize the output DataFrame
	landmark_rule_table, class_col = format_class_col(landmark_rule_table)
	output_df = pd.DataFrame(index=landmark_rule_table[class_col], columns=channel_list, dtype=int)
	output_df = output_df.fillna(-1)  # Default encoding is -1

	# Iterate over each row in the input DataFrame
	for idx, row in landmark_rule_table.iterrows():
		cell_type = row[class_col]
		primary_marker = row['PrimaryMarker']
		secondary_marker = row['SecondaryMarker']
		try:
			tertiary_marker = row['TertiaryMarker']
			if pd.notna(secondary_marker) and pd.notna(tertiary_marker):
				secondary_marker = secondary_marker + '|' + tertiary_marker 
			elif pd.notna(tertiary_marker):
				secondary_marker = tertiary_marker
		except KeyError as e:
			pass
		# Parse the primary marker
		if pd.notna(primary_marker):
			parsed_markers = parse_primary_marker(primary_marker, channel_list)

			# Encode must-have markers
			for marker in parsed_markers['must_have']:
				output_df.loc[cell_type, marker] = 1
			
			# Encode OR expression markers
			for marker in parsed_markers['or_expression']:
				output_df.loc[cell_type, marker] = 2
			
			# Encode strict NOT markers
			for marker in parsed_markers['not']:
				output_df.loc[cell_type, marker] = -3

		# Process Secondary Marker
		if pd.notna(secondary_marker):
			markers = [m.strip() for m in secondary_marker.split('|')]
			for marker in markers:
				if output_df.loc[cell_type, marker] == -1:  # Only update if it's -1
					output_df.loc[cell_type, marker] = 0

	# Post-processing: Convert -1 to -3
	output_df = convert_not_to_strict_not(output_df)


	return output_df


def get_landmark_channel_list(landmark_rule_table: pd.DataFrame):
	# Combine all marker columns into one Series, split by separators, strip operators/spaces, and deduplicate
	markers = (
	pd.concat([landmark_rule_table[col].str.split(r'[|&]', expand=True).stack() for col in landmark_rule_table.columns if col in ['PrimaryMarker','SecondaryMarker','TertiaryMarker']])
	.str.replace(r'[!() ]', '', regex=True)  # Remove !, (, ), and spaces
	.unique())
	return natsorted(markers, alg=ns.IGNORECASE)

def calculate_automated_landmarks(cell_table: pd.DataFrame, markerpos_table: pd.DataFrame, landmark_rule_table: pd.DataFrame, mode="both", subsample=False, subsample_num=None):
	"""
	Python implementation of automated landmarking with mode-specific thresholds
	"""

	# Input validation based on mode
	mode = mode.lower()
	if mode == "both" and (cell_table is None or markerpos_table is None):
		raise ValueError("Both cell_table and markerpos_table required for BOTH mode")
	elif mode == "probability" and markerpos_table is None:
		raise ValueError("markerpos_table required for PROBABILITY mode")
	elif mode == "intensity" and cell_table is None:
		raise ValueError("cell_table required for INTENSITY mode")

	channel_list = get_landmark_channel_list(landmark_rule_table)
	landmark_rule_table, class_col = format_class_col(landmark_rule_table)
	columns_to_select = [class_col, 'PrimaryMarker', 'SecondaryMarker', 'TertiaryMarker']

	# Filter out columns that don't exist in the DataFrame
	existing_columns = [col for col in columns_to_select if col in landmark_rule_table.columns]

	# Create the new DataFrame with only the existing columns
	landmark_rule_table_filt = landmark_rule_table[existing_columns]

	# Get marker columns
	landmark_auto_markertable = pd.concat((landmark_rule_table_filt, convert_rule_table_to_marker_table(landmark_rule_table, channel_list).reset_index(drop=True)), axis=1)
	# Prepare arrays based on mode
	if mode in ["probability", "both"]:
		try:
			probability_columns = []
			for col in channel_list:
				if f"{col}__Probability" in markerpos_table.columns:
					probability_columns.append(f"{col}__Probability")
				elif (('__Subregion' in col) or ('__Mask' in col)) and (f"{col}__Counts__Cell" in cell_table.columns):
					probability_columns.append(f"{col}__Counts__Cell")
				else:
					raise KeyError(f"Could not find the probability column for {col}")
			markerpos_array = np.zeros((len(cell_table), len(probability_columns)))
			for i, col in enumerate(probability_columns):
				if col in markerpos_table.columns:
					markerpos_array[:, i] = markerpos_table[col].values
				elif col in cell_table.columns:
					markerpos_array[:, i] = cell_table[col].values
				else:
					raise KeyError(f"Could not find the probability column for {col}")
		except KeyError as e:
			cols_missing = []
			for col in channel_list:
				if (f"{col}__Probability" not in markerpos_table.columns) or ((('__Subregion' in col) or ('__Mask' in col)) and (f"{col}__Counts__Cell" in cell_table.columns)):
					cols_missing.append(col)
			print(f'Warning: Could not find the probability channels {cols_missing} from the rule table in the marker positivity table! Exiting')
			return None, cols_missing
  
	if mode in ["intensity", "both"]:
		try:
			intensity_columns = []
			for col in channel_list:
				if (('__Subregion' in col) or ('__Mask' in col)) and (f"{col}__Counts__Cell" in cell_table.columns):
					intensity_columns.append(f"{col}__Counts__Cell")
				elif f"{col}" in cell_table.columns:
					intensity_columns.append(f"{col}")
				elif f"{col}__Mean__Cell" in cell_table.columns:
					intensity_columns.append(f"{col}__Mean__Cell")
				elif f"{col}__mean__cell" in cell_table.columns:
					intensity_columns.append(f"{col}__mean__cell")
				else:
					raise KeyError(f"Could not find the intensity column for {col}")

			mean_intensity_array = cell_table[intensity_columns].values
		except KeyError as e:
			cols_missing = []
			intensity_columns = []
			for col in channel_list:
				if (('__Subregion' in col) or ('__Mask' in col)) and (f"{col}__Counts__Cell" in cell_table.columns):
					intensity_columns.append(f"{col}__Counts__Cell")
				elif f"{col}" in cell_table.columns:
					intensity_columns.append(f"{col}")
				elif f"{col}__Mean__Cell" in cell_table.columns:
					intensity_columns.append(f"{col}__Mean__Cell")
				elif f"{col}__mean__cell" in cell_table.columns:
					intensity_columns.append(f"{col}__mean__cell")
				else:
					cols_missing.append(col)
			print(f'Warning: Could not find the intensity channels {cols_missing} from the rule table in the marker positivity table! Exiting')
			return None, cols_missing


	landmark_auto_marker_array = landmark_auto_markertable[channel_list].values
	
	# Initialize results dictionary
	landmarks_auto_info = {}
	
	# Select thresholds based on mode
	if mode == "both":
		thresholds = combined_thresholds
	elif mode == "probability":
		thresholds = probability_thresholds
	else:  # INTENSITY
		thresholds = intensity_thresholds

	# Process each threshold combination
	for thresh in thresholds:
		if mode == "both":
			pos_thresh, neg_thresh, neg_thresh_strict, prctile_pos_thresh, prctile_neg_thresh, prctile_neg_thresh_strict = thresh
			# Calculate probability masks
			above_pos_thresh = markerpos_array > pos_thresh
			above_neg_thresh = markerpos_array > neg_thresh
			above_neg_thresh_strict = markerpos_array > neg_thresh_strict
			
			# Calculate intensity masks
			mean_pos_thresh_ch = np.zeros(len(channel_list))
			mean_neg_thresh_ch = np.zeros(len(channel_list))
			mean_neg_thresh_strict_ch = np.zeros(len(channel_list))
			
			for i in range(len(channel_list)):
				marker_values = mean_intensity_array[:, i]
				positive_mask = marker_values > 0
				if np.any(positive_mask):
					if ("__Subregion" in channel_list[i]) or ("__Mask" in channel_list[i]):
						mean_pos_thresh_ch[i] = np.max(marker_values[positive_mask]) - 0.00001
						mean_neg_thresh_ch[i] = 0
						mean_neg_thresh_strict_ch[i] = 0
					else:
						mean_pos_thresh_ch[i] = np.percentile(marker_values[positive_mask], prctile_pos_thresh)
						mean_neg_thresh_ch[i] = np.percentile(marker_values[positive_mask], prctile_neg_thresh)
						mean_neg_thresh_strict_ch[i] = np.percentile(marker_values[positive_mask], prctile_neg_thresh_strict)
			
			above_prctile_pos_thresh = mean_intensity_array > mean_pos_thresh_ch
			above_prctile_neg_thresh = mean_intensity_array > mean_neg_thresh_ch
			above_prctile_neg_thresh_strict = mean_intensity_array > mean_neg_thresh_strict_ch
			
			landname = f"land_{str(pos_thresh).replace('.', '')}_{str(neg_thresh).replace('.', '')}_{str(neg_thresh_strict).replace('.', '')}_{str(int(prctile_pos_thresh))}"
		
		elif mode == "probability":
			pos_thresh, neg_thresh, neg_thresh_strict = thresh
			
			# Calculate probability masks only
			above_pos_thresh = markerpos_array > pos_thresh
			above_neg_thresh = markerpos_array > neg_thresh
			above_neg_thresh_strict = markerpos_array > neg_thresh_strict
			
			above_prctile_pos_thresh = None
			above_prctile_neg_thresh = None
			above_prctile_neg_thresh_strict = None
			
			landname = f"land_prob_{str(pos_thresh).replace('.', '')}_{str(neg_thresh).replace('.', '')}_{str(neg_thresh_strict).replace('.', '')}"
		
		else:  # mode = INTENSITY
			prctile_pos_thresh, prctile_neg_thresh, prctile_neg_thresh_strict = thresh
			
			# Calculate intensity masks only
			mean_pos_thresh_ch = np.zeros(len(channel_list))
			mean_neg_thresh_ch = np.zeros(len(channel_list))
			mean_neg_thresh_strict_ch = np.zeros(len(channel_list))

			for i in range(len(channel_list)):                    
				marker_values = mean_intensity_array[:, i]
				positive_mask = marker_values > 0
				if np.any(positive_mask):
					if ("__Subregion" in channel_list[i]) or ("__Mask" in channel_list[i]):
						mean_pos_thresh_ch[i] = np.max(marker_values[positive_mask]) - 0.00001
						mean_neg_thresh_ch[i] = 0
						mean_neg_thresh_strict_ch[i] = 0
					else:
						mean_pos_thresh_ch[i] = np.percentile(marker_values[positive_mask], prctile_pos_thresh)
						mean_neg_thresh_ch[i] = np.percentile(marker_values[positive_mask], prctile_neg_thresh)
						mean_neg_thresh_strict_ch[i] = np.percentile(marker_values[positive_mask], prctile_neg_thresh_strict)
			
			above_pos_thresh = None
			above_neg_thresh = None
			above_neg_thresh_strict = None
			
			above_prctile_pos_thresh = mean_intensity_array > mean_pos_thresh_ch
			above_prctile_neg_thresh = mean_intensity_array > mean_neg_thresh_ch
			above_prctile_neg_thresh_strict = mean_intensity_array > mean_neg_thresh_strict_ch
			
			landname = f"land_int_{str(prctile_pos_thresh)}_{str(prctile_neg_thresh)}_{str(prctile_neg_thresh_strict)}"
		
		landmarks_auto_info[landname] = {}
		
		# Process each cell type
		for i in range(len(landmark_auto_markertable)):
			curr_type = landmark_auto_markertable.iloc[i][class_col]
			curr_marker_rules = landmark_auto_marker_array[i]
			
			# Find markers for each rule type
			curr_type_not = np.where(curr_marker_rules == -1)[0]
			curr_type_not_strict = np.where(curr_marker_rules == -3)[0]
			curr_type_and = np.where(curr_marker_rules == 1)[0]
			curr_type_or = np.where(curr_marker_rules == 2)[0]
			# Start with all cells
			if mode == "probability":
				keep_cells = np.arange(markerpos_array.shape[0])
			else:
				keep_cells = np.arange(mean_intensity_array.shape[0])

			# Apply rules based on mode
			if len(curr_type_and) > 0:
				if mode == "both":
					keep_cells = keep_cells[
						np.all(above_pos_thresh[keep_cells][:, curr_type_and], axis=1) & 
						np.all(above_prctile_pos_thresh[keep_cells][:, curr_type_and], axis=1)
					]
				elif mode == "probability":
					keep_cells = keep_cells[
						np.all(above_pos_thresh[keep_cells][:, curr_type_and], axis=1)
					]
				else:  # INTENSITY
					keep_cells = keep_cells[
						np.all(above_prctile_pos_thresh[keep_cells][:, curr_type_and], axis=1)
					]
			
			if len(curr_type_or) > 0 and len(keep_cells) > 0:
				if mode == "both":
					keep_cells = keep_cells[
						np.any(above_pos_thresh[keep_cells][:, curr_type_or], axis=1) & 
						np.any(above_prctile_pos_thresh[keep_cells][:, curr_type_or], axis=1)
					]
				elif mode == "probability":
					keep_cells = keep_cells[
						np.any(above_pos_thresh[keep_cells][:, curr_type_or], axis=1)
					]
				else:  # INTENSITY
					keep_cells = keep_cells[
						np.any(above_prctile_pos_thresh[keep_cells][:, curr_type_or], axis=1)
					]
			
			if len(curr_type_not) > 0 and len(keep_cells) > 0:
				if mode == "both":
					keep_cells = keep_cells[
						~np.any(above_neg_thresh[keep_cells][:, curr_type_not], axis=1) & 
						~np.any(above_prctile_neg_thresh[keep_cells][:, curr_type_not], axis=1)
					]
				elif mode == "probability":
					keep_cells = keep_cells[
						~np.any(above_neg_thresh[keep_cells][:, curr_type_not], axis=1)
					]
				else:  # INTENSITY
					keep_cells = keep_cells[
						~np.any(above_prctile_neg_thresh[keep_cells][:, curr_type_not], axis=1)
					]
			
			if len(curr_type_not_strict) > 0 and len(keep_cells) > 0:
				if mode == "both":
					keep_cells = keep_cells[
						~np.any(above_neg_thresh_strict[keep_cells][:, curr_type_not_strict], axis=1) & 
						~np.any(above_prctile_neg_thresh_strict[keep_cells][:, curr_type_not_strict], axis=1)
					]
				elif mode == "probability":
					keep_cells = keep_cells[
						~np.any(above_neg_thresh_strict[keep_cells][:, curr_type_not_strict], axis=1)
					]
				else:  # INTENSITY
					keep_cells = keep_cells[
						~np.any(above_prctile_neg_thresh_strict[keep_cells][:, curr_type_not_strict], axis=1)
					]
			
			# Subsample
			if subsample and subsample_num is not None:
				keep_cells = np.random.choice(keep_cells, size=min(subsample_num, len(keep_cells)), replace=False)
			
			landmarks_auto_info[landname][curr_type] = keep_cells
	
	# Calculate counts and select best threshold for each cell type
	landmark_auto_names = list(landmarks_auto_info.keys())
	cell_types = landmark_auto_markertable[class_col].values
	counts = np.zeros((len(cell_types), len(landmark_auto_names)))
	
	for i, cell_type in enumerate(cell_types):
		for j, land_name in enumerate(landmark_auto_names):
			counts[i, j] = len(landmarks_auto_info[land_name][cell_type])
	
	# Store counts
	landmarks_auto_info['counts'] = pd.DataFrame(counts,index=cell_types,columns=landmark_auto_names).to_dict()
	return landmarks_auto_info
	
def get_indices_for_celltypes(landmarks_auto_info, th=10):
	"""
	For each celltype, find the first method where the count exceeds the threshold,
	and return the corresponding indices from landmarks_auto_info.

	Parameters:
	- counts_per_threshold_dict: Dict with methods as keys and celltypes with counts as values.
	- landmarks_auto_info: Dict with methods as keys and markers with lists of indices as values.
	- th: Threshold value for counts (default is 10).

	Returns:
	- Dict with celltypes as keys and lists of indices as values.
	"""
	result = {}
	counts_per_threshold_dict = landmarks_auto_info['counts']
	used_th_list = list(counts_per_threshold_dict.keys())
	celltype_list = list(counts_per_threshold_dict[used_th_list[0]].keys())
	# Iterate over each marker
	for celltype in celltype_list:
		# Iterate over each method
		for used_th_params in used_th_list:
			# Check if the count for the marker in this method exceeds the threshold
			if counts_per_threshold_dict[used_th_params][celltype] >= th:
				# Get the indices from landmarks_auto_info for this marker and method
				result[celltype] = landmarks_auto_info[used_th_params][celltype]
				break  # Move to the next marker once the first method is found
		if celltype not in result.keys():
			result[celltype] = []
	return result


def get_landmarks_table_from_indices(landmarks_indices: dict, cell_info_table: pd.DataFrame, image_col = 'fov', cellID_col = 'cellID'):
	results = []
	empty_populations = []
	for i, cellType in tqdm.tqdm(enumerate(landmarks_indices.keys())):
		selected_cells_info = cell_info_table.iloc[landmarks_indices[cellType]][[image_col, cellID_col]]
		if len(selected_cells_info) == 0:
			empty_populations.append(cellType)
			continue
		
		selected_cells_info['class'] = cellType
		results.append(selected_cells_info)
	
	landmarks_table = pd.concat(results, ignore_index=True)
	return landmarks_table

def get_automated_landmarks_table(landmark_rule_table: pd.DataFrame, cellTable: pd.DataFrame, markerpos_table=None,  mode="both", subsample=False, subsample_num=None):
	landmarks_dict = calculate_automated_landmarks(cell_table=cellTable,markerpos_table=markerpos_table, landmark_rule_table=landmark_rule_table, mode=mode, subsample=subsample, subsample_num=subsample_num)
	landmarks_indices = get_indices_for_celltypes(landmarks_dict)
	landmarks_table = get_landmarks_table_from_indices(landmarks_indices, cell_info_table=cellTable)
	return landmarks_table

