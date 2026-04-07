import os
import pandas as pd
import dask.dataframe as dd
import anndata


def read_image_cellTable(parquet_folder_path, image_name, filename_suffix="_cellTable.parquet", columns=None):
	if image_name is None:
		print(f"Error: image_name is None. Returning None.")
		return None
	if not os.path.isfile(os.path.join(parquet_folder_path, f"{image_name}{filename_suffix}")):
		raise FileNotFoundError(f"Cell table file not found for image {image_name} in folder {parquet_folder_path}")
	image_path = os.path.join(parquet_folder_path, f"{image_name}{filename_suffix}")
	suffix = "." +image_path.split('.')[-1]
	return read_table(image_path, suffix=suffix, return_path=False, columns=columns)

def read_table(path, file_id=None, prefix=None, suffix='.csv', return_path=False, columns=None):
	"""
	Attempts to read a tabular file based on the given path or by constructing
	a path using the provided identifiers. Currently supports CSV and Parquet formats.

	Args:
		path (str): The directory path or the full file path.
		file_id (str, optional): The identifier of the file. (name or ID of the file)
		prefix (str, optional): A prefix to prepend to the file identifier when constructing the filename.
		suffix (str, default '.csv'): The file suffix to use if constructing a filename. 
			Options include: '.csv', '.parquet'

	Returns:
		DataFrame: The loaded data from the file.
		str: The full path to the file

	Raises:
		FileNotFoundError: If no file is found according to the provided criteria.
		ValueError: If the file format / suffix is not supported.
	"""
	# Construct potential file paths
	possible_filenames = []
	if file_id is not None:
		if prefix:
			possible_filenames.append(os.path.join(path, f"{prefix}_{file_id}{suffix}"))
			possible_filenames.append(os.path.join(path, f"{prefix}{file_id}{suffix}"))
			possible_filenames.append(os.path.join(path, f"{prefix}_{file_id}"))
			possible_filenames.append(os.path.join(path, f"{prefix}{file_id}"))
		possible_filenames.append(os.path.join(path, f"{file_id}{suffix}"))
		possible_filenames.append(os.path.join(path, f"{file_id}"))
	else:
		# If file_id is not specified, assume path is a direct file path
		possible_filenames = [path, path+suffix]

	# Try to read the file from the constructed paths
	for full_path in possible_filenames:
		if os.path.isfile(full_path):
			if full_path.endswith('.csv'):
				if return_path:
					if columns is not None:
						return pd.read_csv(full_path, usecols=columns), full_path
					else:
						return pd.read_csv(full_path), full_path
				else:
					if columns is not None:
						return pd.read_csv(full_path, usecols=columns)
					else:
						return pd.read_csv(full_path)
			elif full_path.endswith('.parquet'):
				if return_path:
					if columns is not None:
						return pd.read_parquet(full_path, engine="pyarrow", columns=columns), full_path
					else:
						return pd.read_parquet(full_path, engine="pyarrow"), full_path
				else:
					if columns is not None:
						return pd.read_parquet(full_path, engine="pyarrow", columns=columns)
					else:
						return pd.read_parquet(full_path, engine="pyarrow")
			else:
				raise ValueError(f"Unsupported file format for file: {full_path}")

	if os.path.isdir(path): # dask path
		try:
			if return_path:
				if columns is not None:
					return dd.read_parquet(path, columns=columns), path
				else:
					return dd.read_parquet(path), path
			else:
				if columns is not None:
					return dd.read_parquet(path, columns=columns)
				else:
					return dd.read_parquet(path)
		except Exception as e:
			raise FileNotFoundError(f"Table not found using the path, fileID, and prefix given: {path}, {file_id}, {prefix}")
	
	raise FileNotFoundError(f"Table not found using the path, fileID, and prefix given: {path}, {file_id}, {prefix}")

def write_table(data, path, file_nm=None, suffix="", overwrite=True):
	"""
	Writes a DataFrame to a tabular file at the specified path or constructs a path using the provided parameters.

	Args:
		data (DataFrame): The DataFrame to be written to the file.
		path (str): The directory path or the full file path.
		file_nm (str, optional): The name of the file. If None, path is assumed to be the full file name.
		suffix (str, defaults to ".csv" if not provided): The file suffix to use if constructing a filename.
			Options include: '.csv', '.parquet', '.h5ad' (AnnData)
		overwrite (bool, default True): Whether to overwrite the file if it already exists.

	Returns:
		str: The full path to the written file.

	Raises:
		ValueError: If the suffix is not supported.
	"""
	# Check if file_nm is provided
	if file_nm is None:
		full_path = path
	else:
		full_path = os.path.join(path, file_nm)
	
	# Check if the suffix is already present in path/file_nm if not append it
	if len(full_path.split('.')[1:]) > 0:
		path_suffix = "." + ".".join(full_path.split('.')[1:])
	else:
		path_suffix = ""
		if suffix == "":
			suffix = ".csv"
	if path_suffix != suffix:
		if path_suffix in [".csv", ".parquet", ".h5ad"]:
			if suffix != "":
				print(f"The suffix in the path {full_path} is not the same as the suffix {suffix} provided. Using the suffix in the path {path_suffix}.")
			suffix = path_suffix
		else:
			if suffix == "":
				suffix = ".csv"
			if len(path_suffix) > 0:
				print(f"Invalid suffix in path {full_path} is not supported. Using suffix {suffix}.")
				full_path = full_path[:-len(path_suffix)] + suffix
			else:
				full_path = full_path + suffix

	if suffix not in [".csv", ".parquet", ".h5ad"]:
		raise ValueError(f"Unsupported file format: given path {full_path} and suffix {suffix}")

	if os.path.exists(full_path):
		if not overwrite:
			raise FileExistsError(f"File already exists and overwrite is False: {full_path}")
		elif not os.path.isfile(full_path):
			raise FileExistsError(f"Path already exists and is not a file: {full_path}")

	# Write the DataFrame to the file
	if suffix == ".csv":
		data.to_csv(full_path, index=False)
	elif suffix == ".parquet":
		data.to_parquet(full_path, index=False, engine="fastparquet", compression="snappy")
	elif suffix == ".h5ad":
		write_to_anndata(data, full_path)
	else:
		raise ValueError(f"Unsupported file format: {suffix}")

	return full_path

def write_to_anndata(data, full_path, image_col="fov", cell_id_col="cellID"):
	col_names = data.columns.tolist()
	if image_col not in col_names:
		raise ValueError(f"Image column {image_col} not found in the table.")
	if cell_id_col not in col_names:
		raise ValueError(f"Cell ID column {cell_id_col} not found in the table.")

	centroid_cols = []
	if "Centroid_X__Cell__RegionProps" in col_names and "Centroid_Y__Cell__RegionProps" in col_names:
		centroid_cols = ["Centroid_X__Cell__RegionProps", "Centroid_Y__Cell__RegionProps"]
	region_props_cols = [col for col in col_names if col.endswith("__Cell__RegionProps") and col not in centroid_cols]
	population_set_cols = [col for col in col_names if col.startswith("PopulationSet__")]
	non_feature_cols = [image_col, cell_id_col] + region_props_cols + population_set_cols + centroid_cols
	numeric_columns = data.select_dtypes(include='number').columns.tolist()
	non_numeric_columns = [col for col in col_names if col not in numeric_columns and col not in non_feature_cols]
	non_feature_cols = non_feature_cols + non_numeric_columns
	feature_cols = [col for col in col_names if col not in non_feature_cols]

	data = data.copy()
	data["unique_id"] = data[image_col].astype(str) + "__" + data[cell_id_col].astype(str)
	data = data.set_index("unique_id")
	
	# Build AnnData object
	X = data[feature_cols].to_numpy(dtype=float)
	adata = anndata.AnnData(X)
	adata.var_names = feature_cols
	adata.obs_names = data.index

	# Add per-cell metadata (FOV, cellID, region props, etc.)
	meta_cols = [image_col, cell_id_col] + region_props_cols + non_numeric_columns
	for col in meta_cols:
		adata.obs[col] = data[col].values

	# Add population sets (store as categorical if single-label)
	for col in population_set_cols:
		values = data[col]
		if values.apply(lambda x: isinstance(x, list)).any():
			# multi-label case: store in obsm
			print(f"Multi-label population set for column {col}, may not be supported by AnnData or other tools.")
			adata.obs[col] = values
		else:
			# single-label case
			adata.obs[col] = values.astype("category")

	# Add centroids if available
	if centroid_cols:
		adata.obsm["spatial"] = data[centroid_cols].to_numpy(dtype=float)

	# Save to file
	adata.write_h5ad(full_path)
	print(f"AnnData written to: {full_path}")


def check_required_cols(df, required_columns):
	"""
	Checks if all specified required columns exist in the DataFrame.

	Args:
		dataframe (DataFrame): The DataFrame to check.
		required_columns (list of str): List of column names that are required.

	Raises:
		ValueError: If any of the required columns are missing.
	"""
	missing_columns = [col for col in required_columns if ((col not in df.columns) and (col is not None))]
	if missing_columns:
		raise ValueError(f"Required columns missing from the table: {', '.join(missing_columns)}")

def drop_table_cols(table, drop_cols=[], caseSensitive=False, returnTable=True):
	# First, ensure drop_cols is always a list of strings to avoid errors.
	if not isinstance(drop_cols, list):
		raise ValueError("drop_cols should be a list of column names.")
	
	# Create a list of column names to drop from 'table'. The selection of columns
	# is case-sensitive if `caseSensitive` is True; otherwise, it performs a case-insensitive match.
	if caseSensitive:
		drop_cols_all = [x for x in table.columns if x in drop_cols]
	else:
		# Convert both table columns and drop_cols to uppercase for a case-insensitive comparison
		drop_cols_upper = [x.upper() for x in drop_cols]
		drop_cols_all = [x for x in table.columns if x.upper() in drop_cols_upper]
	
	if returnTable:
		# Return table with the specified columns dropped.
		return table.drop(columns=drop_cols_all)
	else:
		# Return column names with specified columns dropped
		return table.columns[~table.columns.isin(drop_cols_all)]

def drop_cellTable_cols(cellTable, drop_cols=[], caseSensitive=False, returnTable=True, drop_area=True):
	default_drop_cols = ['roi', 'ROI', 'fov', 'FOV', 'image', 'IMAGE', 'cellID', 'CELLID', 
					  'centroid_x', 'centroid_X', 'CENTROID_X', 'Centroid_X__Cell__RegionProps', 
					  'centroid_y', 'centroid_Y', 'CENTROID_Y', 'Centroid_Y__Cell__RegionProps', 
					  'BoundingBox_Y1', 'BoundingBox_Y1__Cell__RegionProps', 'BoundingBox_X1', 'BoundingBox_X1__Cell__RegionProps',
					  'BoundingBox_Y2', 'BoundingBox_Y2__Cell__RegionProps', 'BoundingBox_X2', 'BoundingBox_X2__Cell__RegionProps']
	if drop_area:
		default_drop_cols = default_drop_cols + ['area', 'Area', 'AREA', 'Area__Cell__RegionProps']
	return drop_table_cols(cellTable, drop_cols=drop_cols+default_drop_cols, caseSensitive=caseSensitive, returnTable=returnTable)

def find_roi_column(df):
	"""
	Checks if one of the default roi column names are present - returns first one

	Args:
		dataframe (DataFrame): The DataFrame to check.
	
	Returns:
		str: The column name for the ROI (image/FOV) column
	"""
	roi_cols_to_check = ["roi", "ROI", "fov", "FOV", "image", "IMAGE"]
	roi_col = next((col for col in roi_cols_to_check if col in df.columns), None)

	return roi_col
