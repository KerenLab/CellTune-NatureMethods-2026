import os
import time
from typing import List, Dict
from natsort import natsorted, ns

import numpy as np
import pandas as pd
import dask.array as da
import skimage.measure as measure
from scipy.ndimage import distance_transform_edt
from matplotlib import pyplot as plt

from celltune.segmentations import get_seg_borders 
from celltune.images import read_single_tiffs_to_dask_stack
from celltune.images.crops import crop_image_from_pyramidal
from celltune.features.feature_utils import get_excluded_cols, get_region_props_cols, get_neighbor_mask
from celltune.channels.channel_utils import get_channel_indices
from celltune.utils import ensure_list
from celltune.tables import write_table


### FEATURE DISTANCE (ERODE/DILATE)
def get_default_features_dist_dict(resolution_scale=0.4, distances = [0, 2, 4, 20]):
	"""
	Get the default features dist dict.
	For each feature type, we define the distance threshold for the feature extraction.
	The two values are the [max, min] distance from the cell border to calculate features within (negative values are inside of the cell)
	The resolution_scale is used to scale the distance thresholds by a factor of resolution_scale.
	The default resolution_scale is 0.4 micron/pixel.
	The distances are the values [Cell, Erode, Dilate, Env] for the feature extraction in microns (absolute values).
	The default distances are [0, 2, 4, 20] microns, which means for a resolution_scale of 0.4 micron/pixel, the distances are [0, 5, 10, 50] pixels.
	"""
	features_dist_dict = {}
	if distances[0] is not None:
		features_dist_dict["Cell"] = [int(np.ceil(distances[0] / resolution_scale)), -9999]
	if distances[1] is not None:
		features_dist_dict["Erode"] = [int(-1 * np.ceil(distances[1] / resolution_scale)), -9999]
	if distances[2] is not None:
		features_dist_dict["Dilate"] = [int(np.ceil(distances[2] / resolution_scale)), -9999]
	if distances[3] is not None:
		features_dist_dict["Env"] = [int(np.ceil(distances[3] / resolution_scale)), -9999]
	return features_dist_dict

def get_feature_indices_from_dist_img(features_dist_dict: Dict[str, List[int]], dist_img: np.ndarray, resolution_scale=0.4, debug=False) -> Dict[str, np.ndarray]:
	"""
	Extracts indices for feature masks from a distance image according to a struct of distance ranges.
	
	Parameters:
	- features_dist_dict (dict): Keys are feature names, values are 2-element lists [d1, d2] defining distance range [d2, d1].
	- dist_img (ndarray): 2D array of distances.
	
	Returns:
	- features_idxs (dict): Keys are feature names, values are linear indices into a 3D array of shape (dist_img.shape[0], dist_img.shape[1], len(channels)).
	"""
	feature_names = list(features_dist_dict.keys())
	total_pixels = np.sum(dist_img <= 0)
	min_size = int(np.ceil(max(min(20/resolution_scale, total_pixels * 0.75), max(10, 4/resolution_scale)))) # TODO relax condition with custom inputs to features_dist
	if debug:
		print('total_pixels: ', total_pixels)
		print('min_size: ', min_size)

	features_idxs = {}
	
	for feature_name in feature_names:
		d1, d2 = features_dist_dict[feature_name]
		
		# Step 1: Extract pixels within the distance range (d2 < dist <= d1)
		mask = (dist_img <= d1) & (dist_img > d2)
		r_ind, c_ind = np.where(mask)
		# Step 2: If not enough pixels, adjust logic to ensure minimum size of mask
		if len(r_ind) < min_size:
			sorted_dist_all = np.sort(dist_img.ravel())
			sorted_dist_filt = sorted_dist_all[sorted_dist_all > d2]
			
			if len(sorted_dist_filt) < min_size:
				# If still not enough pixels, select the furthest pixel(s) as fallback (shouldn't ever occur)
				max_dist = sorted_dist_all[-1]
				mask = (dist_img == max_dist)
				print(f"Warning: Feature '{feature_name}' failed for feature extraction. Defaults to furthest pixels in crop.")
			else:
				# Use the minimum distance that allows for min_size pixels
				distance_threshold = sorted_dist_filt[min_size-1]  # 0-indexed in Python
				if debug:
					print('distance_threshold: ', distance_threshold)
				mask = (dist_img <= distance_threshold) & (dist_img > d2)
		# Step 3: Get 2D indices from the mask
			r_ind, c_ind = np.where(mask)

		features_idxs[feature_name] = r_ind, c_ind

		if debug:
			plt.figure()
			plt.imshow(mask)
			plt.title(feature_name)
			plt.show()

	return features_idxs

### COMPUTE FEATURES
def compute_region_props_features(seg_label_img, properties=["area", "bbox", "centroid", "label"], cellID_col="cellID", region_props_tag="__Cell__RegionProps"):
	# additional properties you can add: "orientation", "minor_axis_length", "major_axis_length"
	region_props_table = pd.DataFrame(measure.regionprops_table(seg_label_img, intensity_image=None, properties=properties))
	region_props_table = region_props_table[region_props_table['area'] > 0]
	# rename columns to match the properties
	if "label" in properties:
		region_props_table.rename(columns={'label': cellID_col}, inplace=True)
	if "area" in properties:
		region_props_table.rename(columns={'area': 'Area' + region_props_tag}, inplace=True)
	if "centroid" in properties:
		region_props_table.rename(columns={'centroid-0': 'Centroid_Y' + region_props_tag, 'centroid-1': 'Centroid_X' + region_props_tag}, inplace=True)
	if "bbox" in properties:
		region_props_table.rename(columns={'bbox-0': 'BoundingBox_Y1' + region_props_tag, 'bbox-1': 'BoundingBox_X1' + region_props_tag, 'bbox-2': 'BoundingBox_Y2' + region_props_tag, 'bbox-3': 'BoundingBox_X2' + region_props_tag}, inplace=True)
	if "orientation" in properties:
		region_props_table.rename(columns={'orientation': 'Orientation' + region_props_tag}, inplace=True)
	if "minor_axis_length" in properties:
		region_props_table.rename(columns={'minor_axis_length': 'Minor_Axis_Length' + region_props_tag}, inplace=True)
	if "major_axis_length" in properties:
		region_props_table.rename(columns={'major_axis_length': 'Major_Axis_Length' + region_props_tag}, inplace=True)
	return region_props_table

### COMPUTE FEATURES

def compute_cell_features_crop(ch_img_stack, seg_label_img, curr_image: str, channel_names: List[str],
								 features_dist_dict: Dict[str, List[int]], operations = ["Mean", "Max", "Var", "Counts"], 
								   seg_name="segmentation_labels",
									 image_col="fov", 
									 cellID_col="cellID",
									   region_props_tag="__Cell__RegionProps", 
										progress_handler = None,
										shared_progress_val = None, resolution_scale=0.4, crop_offset_y=0, crop_offset_x=0):
	
	if isinstance(ch_img_stack, da.Array):
		ch_img_stack = ch_img_stack.compute()
	if isinstance(seg_label_img, da.Array):
		seg_label_img = seg_label_img.compute()

	_, seg_bord_label_img = get_seg_borders(seg_label_img)
	# region props on segmentation 
	region_props_table = compute_region_props_features(seg_label_img, cellID_col=cellID_col, region_props_tag=region_props_tag)
	[centroid_x_col, centroid_y_col, area_col, bbox_y1_col, bbox_x1_col, bbox_y2_col, bbox_x2_col] = get_region_props_cols(region_props_table, specific_cols=["Centroid_X", "Centroid_Y", "Area", "BoundingBox_Y1", "BoundingBox_X1", "BoundingBox_Y2", "BoundingBox_X2"])
	n_cells = len(region_props_table[cellID_col])
	
	if len(ch_img_stack.shape) == 3:
		n_channels = ch_img_stack.shape[2]
	else:
		n_channels = 0

	if n_cells > 0 and n_channels > 0:
		feature_names = list(features_dist_dict.keys())
		n_features = len(feature_names)
		n_operations = len(operations)
		
		cell_feature_columns = [f"{ch}__{op}__{feat}" 
									for ch in channel_names
									for op in operations
									for feat in feature_names 
									]

		# calculate bounding box with buffer for each cell
		(min_row, min_col, max_row, max_col) = region_props_table[bbox_y1_col], region_props_table[bbox_x1_col], region_props_table[bbox_y2_col], region_props_table[bbox_x2_col]
		buffer_px = int( 5 * (np.ceil(np.max([max_row - min_row, max_col - min_col]) / 10) + 1) * 10)
		# add buffer to adjusted bounding box to account for padding the image
		region_props_table[bbox_y1_col + "_adjusted"] = region_props_table[bbox_y1_col] + buffer_px 
		region_props_table[bbox_x1_col + "_adjusted"] = region_props_table[bbox_x1_col] + buffer_px
		region_props_table[bbox_y2_col + "_adjusted"] = region_props_table[bbox_y2_col] + buffer_px
		region_props_table[bbox_x2_col + "_adjusted"] = region_props_table[bbox_x2_col] + buffer_px


		# pad images
		ch_img_stack = np.pad(ch_img_stack, ((buffer_px, buffer_px), (buffer_px, buffer_px), (0, 0)), mode='constant')
		seg_label_img = np.pad(seg_label_img, ((buffer_px, buffer_px), (buffer_px, buffer_px)), mode='constant')
		seg_bord_label_img = np.pad(seg_bord_label_img, ((buffer_px, buffer_px), (buffer_px, buffer_px)), mode='constant')
		
		# initialize feature array
		cell_features_array_crop = np.zeros((n_cells, n_channels * n_operations * n_features))

		increment_val = 100/len(region_props_table[cellID_col]) * 100
		total_cells = len(region_props_table[cellID_col])
		# extract features for each cell 
		for j, cell_id in enumerate(region_props_table[cellID_col].values):
			if progress_handler is not None and progress_handler.stop_event.is_set():
				print('Stopped inside loop! ')
				return None
			cell_region_props = region_props_table[region_props_table[cellID_col] == cell_id]
			min_row, min_col, max_row, max_col = int(cell_region_props[bbox_y1_col + "_adjusted"].iloc[0]), int(cell_region_props[bbox_x1_col + "_adjusted"].iloc[0]), int(cell_region_props[bbox_y2_col + "_adjusted"].iloc[0]), int(cell_region_props[bbox_x2_col + "_adjusted"].iloc[0])
			x, y, w, h = min_col, min_row, max_col - min_col, max_row - min_row
			r_idxs = slice((y - h * 3)-1, (y + h * 4))
			c_idxs = slice((x - w * 3)-1, (x + w * 4))

			single_cell_crops = ch_img_stack[r_idxs, c_idxs, :]
			single_cell_crops_seg_lab = (seg_label_img[r_idxs, c_idxs] == cell_id)
			single_cell_crops_seg_lab_bord = (seg_bord_label_img[r_idxs, c_idxs] == cell_id)
			
			dist_img = distance_transform_edt(~single_cell_crops_seg_lab_bord.astype(bool)) * (1 - 2 * single_cell_crops_seg_lab.astype(float))

			features_idxs = get_feature_indices_from_dist_img(features_dist_dict, dist_img, resolution_scale=resolution_scale, debug = False)
			curr_cell_features = np.zeros((n_channels, n_operations, n_features))

			for i, feature_name in enumerate(feature_names):
				r_ind, c_ind = features_idxs[feature_name]
				feature_values = single_cell_crops[r_ind, c_ind, :]
				mask = feature_values != 0
				count_nonzero = np.sum(mask, axis=0)
				for k, op in enumerate(operations):
					if op == "Mean":
						curr_cell_features[:, k, i] = np.mean(feature_values, axis=0)
					elif op == "Max":
						curr_cell_features[:, k, i] = np.max(feature_values, axis=0)
					elif op == "Var":
						# Calculate variance
						if mask.any():
							mean_nonzero = np.divide(np.sum(feature_values*mask, axis=0), count_nonzero,
													out=np.zeros_like(count_nonzero, dtype=float), where=count_nonzero > 1)
							curr_cell_features[:, k, i] = np.divide(np.sum(((feature_values - mean_nonzero) * mask) ** 2, axis =0), count_nonzero-1, 
													out=np.zeros_like(count_nonzero, dtype=float), where=count_nonzero > 1)
						else:
							curr_cell_features[:, k, i] = 0
					elif op == "Counts":
						curr_cell_features[:, k, i] = count_nonzero / feature_values.shape[0]
			if "Var" in operations:
				var_idx = operations.index("Var")
				curr_cell_features[:, var_idx, :][np.isnan(curr_cell_features[:, var_idx, :])] = 0

			cell_features_array_crop[j, :] = curr_cell_features.flatten()
			if j % 100 == 0:
				if progress_handler:
					shared_progress_val.value += increment_val  
					progress_handler.advance_to_val(value=shared_progress_val.value, text='Calculating features...')
				else:
					print(f"Calculating features... {round(j/total_cells*100, 2)}% ... Finished {j} / {total_cells} cells.")
					
		cell_features_crop = pd.DataFrame(cell_features_array_crop, columns=cell_feature_columns)
		cell_features_crop[image_col] = curr_image
	else:
		cell_features_crop = pd.DataFrame({image_col: [curr_image] * n_cells})
		
	cell_features_crop[cellID_col] = region_props_table[cellID_col].values
	cell_features_crop[area_col] = region_props_table[area_col].values
	cell_features_crop[centroid_x_col] = region_props_table[centroid_x_col].values + crop_offset_x
	cell_features_crop[centroid_y_col] = region_props_table[centroid_y_col].values + crop_offset_y
	cell_features_crop[bbox_y1_col] = region_props_table[bbox_y1_col].values + crop_offset_y
	cell_features_crop[bbox_x1_col] = region_props_table[bbox_x1_col].values + crop_offset_x
	cell_features_crop[bbox_y2_col] = region_props_table[bbox_y2_col].values + crop_offset_y
	cell_features_crop[bbox_x2_col] = region_props_table[bbox_x2_col].values + crop_offset_x
	
	return cell_features_crop





def compute_cell_features_image_pyramidal(image_path: str, curr_image: str, channel_names: List[str],
								 features_dist_dict: Dict[str, List[int]], operations = ["Mean", "Max", "Var", "Counts"],
								   seg_name="segmentation_labels",
									 image_col="fov", 
									 cellID_col="cellID",
									   region_props_tag="__Cell__RegionProps", 
										progress_handler = None,
										shared_progress_val = None, resolution_scale=0.4):
	
	# read images
	multiscale_pyramid = [read_single_tiffs_to_dask_stack(image_path, channel_names)[0]]
	full_channel_names = channel_names
	seg_multiscale_pyramid = [read_single_tiffs_to_dask_stack(image_path, [seg_name])[0]]
	
	crop_names, crop_images, crop_segs, crop_coords, crop_keep_cells, _, _ = crop_image_from_pyramidal(multiscale_pyramid, full_channel_names, seg_multiscale_pyramid, channels=channel_names, image_name=curr_image)
	cell_features_image_crops = []
	crop_all_cells = []
	for i, crop_name in enumerate(crop_names):
		crop_image = crop_images[i].compute()
		crop_seg = crop_segs[i].compute()
		curr_crop_keep_cells = crop_keep_cells[i]
		crop_offset_y, crop_offset_x, _, _ = crop_coords[i]
		cell_features_crop = compute_cell_features_crop(crop_image, crop_seg, crop_name, channel_names, features_dist_dict, operations,
														seg_name=seg_name, image_col=image_col, cellID_col=cellID_col, region_props_tag=region_props_tag,   
														progress_handler = None, shared_progress_val = None, resolution_scale=resolution_scale, crop_offset_y=crop_offset_y, crop_offset_x=crop_offset_x)
		#cell_features_crop["crop"] = crop_name
		cell_features_crop[image_col] = curr_image
		crop_all_cells.append(cell_features_crop[cellID_col].values)
		cell_features_crop = cell_features_crop[cell_features_crop[cellID_col].isin(curr_crop_keep_cells)]
		cell_features_image_crops.append(cell_features_crop)
		print(f"{curr_image} - {round(i/len(crop_names)*100, 2)}% ... Finished {i} / {len(crop_names)} crops.")

	cell_features_image = pd.concat(cell_features_image_crops, ignore_index=True)
	
	return cell_features_image, crop_all_cells, crop_keep_cells

		

### COMPUTE NEIGHBOR FEATURES
def compute_neighbor_features_image(cellTable, curr_image, image_col="fov", cellID_col="cellID", exclude_region_props=True, exclude_cols=[], fun="max"):
	"""
	Compute neighbor cell feature table for a single image using centroid locations.
	Vectorized implementation for better performance.
	"""
	exclude_cols = get_excluded_cols(cellTable, image_col=image_col, cellID_col=cellID_col, exclude_region_props=exclude_region_props, exclude_cols=exclude_cols)
	[centroid_x_col, centroid_y_col, area_col] = get_region_props_cols(cellTable, specific_cols=["Centroid_X", "Centroid_Y", "Area"])

	if isinstance(fun, list):
		fun = fun[0] # TODO handle computing multiple neighbor features functions
	neighbor_feature_tag = "Neighbor" + str.capitalize(fun)
	
	cellTable_image = cellTable[cellTable[image_col] == curr_image]
	# Compute neighbor mask
	neighbor_mask = get_neighbor_mask(cellTable_image, max_neigh_gap=10, centroid_x_col=centroid_x_col, centroid_y_col=centroid_y_col, area_col=area_col)

	# Get feature columns and prepare output column names
	feature_cols = [col for col in cellTable_image.columns if col not in exclude_cols] # TODO automatically determine other info cols to exclude?
	if len(feature_cols) == 0:
		return None
	
	neighbor_varnames = [f"{col}__{neighbor_feature_tag}" for col in feature_cols]
	
	# Extract feature values
	feature_values = cellTable_image[feature_cols].to_numpy()
	
	# Initialize output array
	neighbor_features = np.zeros((len(cellTable_image), len(feature_cols)))

	if fun == "sum":
		# For each feature column, multiply mask with values and sum
		neighbor_features = neighbor_mask @ feature_values
	else:  # fun == "max"
		neighbor_features = compute_max_neighbor_features(neighbor_mask, feature_values)
	
	# Create output DataFrame
	neighbor_features_image = pd.DataFrame(
		neighbor_features,
		columns=neighbor_varnames,
		index=cellTable_image.index
	)
		
	# Add image_col and cellID
	neighbor_features_image = pd.concat([cellTable_image[[image_col, cellID_col]], neighbor_features_image], axis=1)
	
	# Preserve original dtypes
	for col, orig_col in zip(neighbor_varnames, feature_cols):
		neighbor_features_image[col] = neighbor_features_image[col].astype(
			cellTable_image[orig_col].values.dtype
		)
	
	return neighbor_features_image


def compute_max_neighbor_features(neighbor_mask, feature_values):
	"""
	Compute the maximum feature value among neighbors for each cell.
	
	Parameters:
	- neighbor_mask (np.ndarray): A boolean matrix of shape (n_cells, n_cells) indicating neighbor relationships.
	- feature_values (np.ndarray): A matrix of shape (n_cells, n_features) with feature values for each cell.
	
	Returns:
	- np.ndarray: A matrix of shape (n_cells, n_features) with the maximum feature value among neighbors for each cell.
	"""
	n_cells, n_features = feature_values.shape
	
	max_neighbor_features= np.zeros((n_cells, n_features), dtype=feature_values.dtype)
	# Convert neighbor_mask to sparse matrix for efficiency
	
	# For each feature, compute max across neighbors using sparse matrix
	for i in range(n_cells):
		if np.any(neighbor_mask[i]):
			neighbor_values = feature_values[neighbor_mask[i, :], :]
			max_neighbor_features[i, :] = np.max(neighbor_values, axis=0)
	
	return max_neighbor_features

def compute_neighbor_features(cellTable, image_col="fov", cellID_col="cellID", exclude_region_props=True, exclude_cols=[], fun="max"):
	"""
	Compute neighbor cell feature table from cellTable.
	Processes one image at a time and merges results.
	"""
	exclude_cols = get_excluded_cols(cellTable, image_col=image_col, cellID_col=cellID_col, exclude_region_props=exclude_region_props, exclude_cols=exclude_cols)

	image_list = cellTable[image_col].unique()
	
	neighbor_features_tables_list = []
	
	for curr_image in image_list:
		print(f"Computing neighbor features for image: {curr_image}")
		cellTable_image = cellTable[cellTable[image_col] == curr_image]
		if cellTable_image.empty:
			continue
		neighbor_features_image = compute_neighbor_features_image(cellTable_image, curr_image, image_col=image_col, cellID_col=cellID_col, exclude_region_props=exclude_region_props, exclude_cols=exclude_cols, fun=fun)
		if neighbor_features_image is not None:
			neighbor_features_tables_list.append(pd.DataFrame(neighbor_features_image))
	if not neighbor_features_tables_list:
		return None
	# Concatenate all results
	neighbor_features = pd.concat(neighbor_features_tables_list, ignore_index=True)
	
	# Ensure consistent data types
	if image_col in cellTable.columns:
		neighbor_features[image_col] = neighbor_features[image_col].astype(cellTable[image_col].dtype)
	if cellID_col in cellTable.columns:
		neighbor_features[cellID_col] = neighbor_features[cellID_col].astype(cellTable[cellID_col].dtype)
		
	return neighbor_features


def compute_neighbor_features_pyramidal(cellTable, crop_all_cells, crop_keep_cells, image_col="fov", cellID_col="cellID", exclude_region_props=True, exclude_cols=[], fun="max"):
	neighbor_features_tables_list = []
	for i, curr_crop_keep_cells in enumerate(crop_keep_cells):
		if len(curr_crop_keep_cells) > 0:
			curr_crop_all_cells = crop_all_cells[i]
			cell_features_crop = cellTable[cellTable[cellID_col].isin(curr_crop_all_cells)]
			neighbor_features_crop = compute_neighbor_features(cell_features_crop, image_col=image_col, cellID_col=cellID_col, exclude_region_props=exclude_region_props, exclude_cols=exclude_cols, fun=fun)
			if neighbor_features_crop is not None:  
				neighbor_features_crop = neighbor_features_crop[neighbor_features_crop[cellID_col].isin(curr_crop_keep_cells)]
				neighbor_features_tables_list.append(neighbor_features_crop)
			else:
				print(f"No neighbor features computed for crop {i}, which has {len(curr_crop_all_cells)} cells")

	if len(neighbor_features_tables_list) == 0:
		return None
	# Concatenate all results
	neighbor_features = pd.concat(neighbor_features_tables_list, ignore_index=True)
	# sort by cellID, remove index
	neighbor_features = neighbor_features.sort_values(by=cellID_col).reset_index(drop=True)
	return neighbor_features

def compute_cell_and_neighbor_features_image(image_path: str, curr_image: str, channels: List[str],
											  features_dist_dict: Dict[str, List[int]], operations = ["Mean", "Max", "Var", "Counts"],
												seg_name="segmentation_labels",
												  image_col="fov",
													cellID_col="cellID",
													  region_props_tag="__Cell__RegionProps", resolution_scale=0.4,
													  progress_handler = None,
													  shared_progress_val=None,
													  compute_neighbor=True):
	columns_to_exclude_from_final_df = []

	cell_features_image, crop_all_cells, crop_keep_cells = compute_cell_features_image_pyramidal(image_path, curr_image, channels, features_dist_dict=features_dist_dict, operations=operations, seg_name=seg_name, image_col=image_col,
													   cellID_col=cellID_col, region_props_tag=region_props_tag, resolution_scale=resolution_scale, progress_handler=progress_handler, shared_progress_val=shared_progress_val)

	if cell_features_image is None:
		print('Interrupted in compute_cell_and_neighbor_features_image')
		return None
	
	if compute_neighbor:
		neighbor_features_image = compute_neighbor_features_pyramidal(cell_features_image, crop_all_cells, crop_keep_cells, image_col=image_col, cellID_col=cellID_col, exclude_region_props=True, exclude_cols=[])
		# merge the two tables on image and cellID
		if neighbor_features_image is None:
			cell_and_neighbor_features_image = cell_features_image
		else:
			cell_and_neighbor_features_image = pd.merge(cell_features_image, neighbor_features_image, on=[image_col, cellID_col], how="left")
	else:
		cell_and_neighbor_features_image = cell_features_image
	
	# sort columns such that features that start with the same channel name are next to each other
	# first ensure image and cellID are at the front
	first_cols = [image_col, cellID_col]
	region_props_cols = get_region_props_cols(cell_and_neighbor_features_image)
	other_cols = natsorted(set(cell_and_neighbor_features_image.columns) - set(first_cols) - set(region_props_cols), alg=ns.IGNORECASE)
	other_cols = [col for col in other_cols if col not in columns_to_exclude_from_final_df]
	cell_and_neighbor_features_image = cell_and_neighbor_features_image[first_cols + region_props_cols + other_cols]
	cell_and_neighbor_features_image = cell_and_neighbor_features_image.sort_values(by=cellID_col).reset_index(drop=True)
	max_cellID = cell_and_neighbor_features_image[cellID_col].max()
	if max_cellID < 65535:
		cell_and_neighbor_features_image['cellID'] = cell_and_neighbor_features_image['cellID'].astype('uint16')
	elif max_cellID < 4294967295:
		cell_and_neighbor_features_image['cellID'] = cell_and_neighbor_features_image['cellID'].astype('uint32')
	else:
		cell_and_neighbor_features_image['cellID'] = cell_and_neighbor_features_image['cellID'].astype('uint64')
	return cell_and_neighbor_features_image



### MULTIPLE IMAGES & MULTIPROCESSING
def compute_cell_features_single_tiff_images(image_paths, image_names, channels, 
										operations = ["Mean", "Max", "Var", "Counts"], image_col="fov", resolution_scale=0.4,
										use_multiprocessing=False, n_processes: int=1, 
										progress_handler =None,
										compute_neighbor=True, output_dir:str=None):  
	features_dist_dict = get_default_features_dist_dict(resolution_scale=resolution_scale)
	return compute_cell_features_multiple_images(image_paths, image_names, channels, features_dist_dict, operations, image_col=image_col, resolution_scale=resolution_scale, use_multiprocessing=use_multiprocessing, n_processes=n_processes, progress_handler=progress_handler, compute_neighbor=compute_neighbor, output_dir=output_dir)


def compute_cell_features_multiple_images(image_paths, image_names, channels, 
										features_dist_dict, operations = ["Mean", "Max", "Var", "Counts"], image_col="fov", resolution_scale=0.4,
										use_multiprocessing=False, n_processes: int=1, 
										progress_handler =None,
										compute_neighbor=True, output_dir:str=None):  # Add worker thread parameter to check for cancellation
	"""
	Compute features for multiple images with comprehensive error handling.
	Returns (success, result) tuple where result is either DataFrame or error message.
	"""
	print(f"Extracting cell features for {len(image_names)} images")
	print('Channels used: ', channels)
	tic = time.time()
	image_paths = ensure_list(image_paths)
	image_names = ensure_list(image_names)
	channels = ensure_list(channels)
	cell_features_list = []
	results_paths_list = []
	errors = []

	total_images = len(image_names)
	completed_images = 0
	
	# if progress_handler is not None:
	# 	progress_handler.think_progress_animate(text='Processing... Please be patient.')
	# 	shared_progress_val = progress_handler.shared_val
	# else:
	# 	shared_progress_val = None

	if not use_multiprocessing:
		n_processes = 1

	if use_multiprocessing and n_processes > 1:
		print(f"Using {n_processes} processes for multiprocessing")
		from celltune.utils.multiprocessing import get_multiprocessing_context
		ctx = get_multiprocessing_context()
		pool = ctx.Pool(n_processes)
		try:
			args = [(i, image_paths[i], image, channels.copy(), features_dist_dict, operations, image_col, resolution_scale, None, None, compute_neighbor) # TODO - remove progress handler and shared progress value None
				   for i, image in enumerate(image_names)]
			# Use imap instead of map to process results as they come in
			for i, (success, result) in enumerate(pool.imap(compute_features_worker, args)):
				image = image_names[i]
				if success:
					if output_dir is not None:
						result_path = write_table(result, os.path.join(output_dir, f"{image}_cellTable.parquet"), suffix=".parquet")
						results_paths_list.append(result_path)
					else:
						cell_features_list.append(result)
					completed_images += 1
					if progress_handler is not None:
						progress_handler.advance_to_val(value=completed_images/total_images*99, text=f'Completed {completed_images} / {total_images} images.')
				else:
					if result is None or (progress_handler is not None and progress_handler.stop_event.is_set()):
							print('Operation interrupted')
							return False, "Operation cancelled"
					errors.append(result)  # result contains error message

		except Exception as e:
			print('error in pool, ', e)
			return False, f"Pool execution error: {str(e)}"
		finally:
			from celltune.utils.multiprocessing import safe_close_pool
			safe_close_pool(pool)
	else:
		for i, image in enumerate(image_names):
			success, result = compute_features_worker(
				(i, image_paths[i], image, channels, features_dist_dict, operations, image_col, resolution_scale, None, None, compute_neighbor)
			)
			if success:
				if output_dir is not None:
					result_path = write_table(result, os.path.join(output_dir, f"{image}_cellTable.parquet"), suffix=".parquet")
					results_paths_list.append(result_path)
				else:
					cell_features_list.append(result)
				completed_images += 1
				if progress_handler is not None:
					progress_handler.advance_to_val(value=completed_images/total_images*99, text=f'Completed {completed_images} / {total_images} images.')
			else:
				if result is None:
					return False, "Operation cancelled"

				errors.append(result)

	# Handle case where no features were successfully computed
	if not cell_features_list and not results_paths_list:
		if errors:
			return False, f"Failed to compute any features. Errors:\n" + "\n".join(errors)
		return False, "No features were computed (no errors reported)"

	# Handle case where some images failed but others succeeded
	if errors:
		print("Some images failed processing:")
		for error in errors:
			print(error)

	if output_dir is not None:
		return True, output_dir
	else:
		try:
			cell_features_multiple_images = pd.concat(cell_features_list, ignore_index=True)
			print(f"Time taken to calculate features: {time.time() - tic:.2f} seconds")
			return True, cell_features_multiple_images
		except Exception as e:
			return False, f"Error concatenating results: {str(e)}"

def compute_features_worker(args):
	"""
	Worker function for computing features with error handling.
	Returns (success, result) tuple where result is either the features or error message.
	"""
	import dask.config
	dask.config.set(scheduler="single-threaded")
	try:
		index, image_path, image, channels, features_dist_dict, operations, image_col, resolution_scale, progress_handler, shared_progress_val, compute_neighbor = args
		cell_features_image = compute_cell_and_neighbor_features_image(image_path, image, channels, features_dist_dict, operations, image_col=image_col, resolution_scale=resolution_scale, progress_handler=progress_handler, shared_progress_val=shared_progress_val, compute_neighbor=compute_neighbor)

		if cell_features_image is None:
			return False, None
		else:
			return True, cell_features_image
	except Exception as e:
		print(f'Error caught inside feature worker {e}')
		error_msg = f"Error processing image {image}: {e}"
		return False, str(error_msg)

