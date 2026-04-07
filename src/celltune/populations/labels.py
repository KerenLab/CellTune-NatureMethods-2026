
from celltune.utils import ismember
from celltune.tables import read_table, check_required_cols, find_roi_column


def read_cell_labels(labels_path, labels_id=None, labels_prefix="labels", suffix='.csv', roi_col="fov", cellID_col="cellID", class_col="class", display_msg=True):
	"""
	Reads a labels file using read_table function, ensures specified required columns are present.

	Args:
		labels_path (str): Path to the labels file.
		labels_id (str, optional): Identifier of the table file. (name or ID of table file)
		labels_prefix (str, default "labels"): Prefix for the file.
		suffix (str, default '.csv'): File extension.
		roi_col (str, default 'fov'): Name of the column representing the Region of Interest (or image/FOV).
		cellID_col (str, default 'cellID'): Name of the column representing the Cell ID.

	Returns:
		DataFrame: The loaded and validated labels table.
		str: The full path to the file
		str: The column name for the ROI (image/FOV) column

	Raises:
		FileNotFoundError, ValueError: If the labels cannot be read or required columns are missing.
	"""
	labels, labels_full_path = read_table(labels_path, labels_id, labels_prefix, suffix, return_path=True)

	if roi_col is None:
		roi_col = find_roi_column(labels)

	if class_col is None:
		if "class" in labels.columns:
			class_col = "class"
		elif "label" in labels.columns:
			class_col = "label"
		elif "CellType" in labels.columns:
			class_col = "CellType"
		else:
			raise ValueError("No class column found in labels.")

	labels = check_cell_labels(labels, roi_col=roi_col, cellID_col=cellID_col, class_col=class_col)

	if display_msg:
		print(f"Successfully read {labels.shape[0]} labels from: {labels_full_path}")
		if roi_col is None:
			print("No ROI/FOV/Image column found.")
		else:
			print(f"ROI column = {roi_col}")
		print(f"cellID column = {cellID_col}")
		print(f"class column = {class_col}")

	return labels, labels_full_path, roi_col


def check_cell_labels(labels, cellTable=None, roi_col="fov", cellID_col="cellID", class_col="class", idx_col="idx"):           
	"""
	Perform basic checks and formatting of cell labels DataFrame.
	
	Args:
		labels (DataFrame): DataFrame containing cell labels.
		cellTable (DataFrame, optional): DataFrame containing cell information.
		roi_col (str, optional): Column name for region of interest (default is "fov").
		cellID_col (str, optional): Column name for cell IDs (default is "cellID").
		class_col (str, optional): Column name for cell classes (default is "class").
		idx_col (str, optional): Column name for indices (default is "idx").
	
	Returns:
		DataFrame: Formatted cell labels DataFrame.

	Raises:
		Exception: If required columns are missing or if rows in labels are missing in cellTable.
	"""
	
	# Check if required columns are present in labels DataFrame
	check_required_cols(labels, [roi_col, cellID_col, class_col])
	
	# If cellTable is provided, perform additional checks
	if cellTable is not None:
		# Check if required columns are present in cellTable DataFrame
		check_required_cols(cellTable, [roi_col, cellID_col])
		
		# Check for missing rows in cellTable
		ismem, idx = ismember(labels[[roi_col, cellID_col]], cellTable[[roi_col, cellID_col]], 'rows')
		if any(ismem == 0):
			raise Exception(f'Rows ({roi_col}, {cellID_col}) in labels missing in cellTable')
		
		# Update indices in labels if they don't match with cellTable
		if (idx_col not in labels.columns) or not (labels[idx_col] == idx).all():
			labels[idx_col] = idx
			print("Updated indices for Labels")  
    
	# Reorder columns in labels DataFrame
	if idx_col in labels.columns:
		labels = labels[[idx_col, roi_col, cellID_col, class_col]]
	else:
		labels = labels[[roi_col, cellID_col, class_col]]
	
	return labels