import os
import joblib
import pandas as pd
import numpy as np
from celltune.tables import read_image_cellTable, read_table, check_required_cols

def save_model(model, save_model_path, model_filename):
	os.makedirs(save_model_path, exist_ok=True)
	model_path = os.path.join(save_model_path, model_filename)
	joblib.dump(model, model_path)
	print(f"Saved model to {model_path}")
	return model_path

def load_model(model_path):
	model = joblib.load(model_path)
	print(f"Loaded model from {model_path}")
	return model

def load_training_data(training_labels, features, cellTable=None, cellTable_path=None, roi_col="fov", cellID_col="cellID",
                           image_cellTable_filename_suffix="_cellTable.parquet"):
    """
    Load training cell data efficiently from cellTable, parquet, or partitioned parquet files.
    
    Parameters
    ----------
    training_labels : pd.DataFrame
        Must have columns: fov, cellID (and optionally idx, class)
    cellTable : pd.DataFrame
        CellTable Data
    cellTable_path : str
        Path to parquet file or folder containing fov-partitioned parquet files
    features : list
        Feature column names to load
    
    Returns
    -------
    pd.DataFrame
        Training cell data with columns: features + ["fov", "cellID"]
        Rows in same order as training_labels
    """
    if features is None:
        numeric_columns = cellTable.select_dtypes(include=[np.number]).columns
        features = [col for col in numeric_columns if col not in [roi_col, cellID_col]]
    columns_to_load = features + [roi_col, cellID_col]

    if cellTable is not None and isinstance(cellTable, pd.DataFrame) and all(col in cellTable.columns for col in columns_to_load):
        check_required_cols(cellTable, columns_to_load)
        training_data = training_labels[[roi_col, cellID_col]].merge(cellTable[columns_to_load], on=[roi_col, cellID_col], how='left')
    elif cellTable_path is not None:
        if os.path.isfile(cellTable_path):
            cellTable = read_table(cellTable_path)
            check_required_cols(cellTable, columns_to_load)
            training_data = training_labels[[roi_col, cellID_col]].merge(cellTable[columns_to_load], on=[roi_col, cellID_col], how='left')
        elif os.path.isdir(cellTable_path):
            # Group training labels by image for efficient loading
            grouped = training_labels.groupby(roi_col, sort=False)
            
            dfs = []
            for image, group in grouped:
                # Read only this image's cellTable with only needed columns
                image_data = read_image_cellTable(cellTable_path, image, filename_suffix=image_cellTable_filename_suffix,columns=columns_to_load)
                # Filter to only the cellIDs we need
                cellIDs_needed = group[cellID_col].values
                mask = image_data[cellID_col].isin(cellIDs_needed)
                image_subset = image_data[mask]
                dfs.append(image_subset)
            
            # Concatenate all image data
            training_data = pd.concat(dfs, ignore_index=True)
            training_data = training_labels[[roi_col, cellID_col]].merge(training_data, on=[roi_col, cellID_col], how='left')
    else:
        training_data = None
        raise ValueError("Could not load training data. Must provide either cellTable (pandas DataFrame)with all required columns or cellTable_path to a parquet file or folder containing fov-partitioned parquet files.")

    return training_data
