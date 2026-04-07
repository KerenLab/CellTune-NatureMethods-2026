import pandas as pd
import numpy as np
import os 
from celltune.utils import ismember

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from celltune.populations.labels import check_cell_labels
from celltune.tables import drop_cellTable_cols, read_image_cellTable, read_table, write_table
from celltune.machine_learning.tree_based_methods import check_gpu, train_xgboost, train_catboost, train_lightgbm, train_rf, predict, pred_output_nm
from celltune.classification.classification_utils import save_model, load_training_data

def ct_train_test_split(X_comb, y_comb, n_epochs="validation", labels=None, val_idxs=None, val_frac=0.2, seed=29, idx_col="idx"):
	# Check if validation set is requested
	if n_epochs == "validation" and (val_idxs is None or labels is None):
		# Split data into training and validation sets
		X_train, X_val, y_train, y_val = train_test_split(X_comb, y_comb, test_size=val_frac, random_state=seed)
	elif n_epochs == "validation":
		# Convert val_idxs to list if it's a DataFrame or Series
		if isinstance(val_idxs, pd.DataFrame):
			val_idxs = val_idxs[idx_col].tolist()
		elif isinstance(val_idxs, pd.Series):
			val_idxs = val_idxs.tolist()
		
		# Identify validation set indices
		val_label_ismem, _ = ismember(labels[idx_col].tolist(), val_idxs)
		
		# Select training and validation set based on indices
		X_train = X_comb.iloc[np.where(~val_label_ismem)[0], :]
		X_val = X_comb.iloc[np.where(val_label_ismem)[0], :]
		y_train = y_comb[np.where(~val_label_ismem)[0]]
		y_val = y_comb[np.where(val_label_ismem)[0]]
	else: # no validation, train with all labels
		X_train = X_comb
		y_train = y_comb
		X_val = None
		y_val = None
	
	return X_train, X_val, y_train, y_val


def train(labels, cellTable, method='xgboost', n_epochs='validation', val_idxs=None, val_frac=0.2, use_gpu=True, label_encoder=None, class_balancing=False, seed=29, to_save_model=False, save_model_path=None, roi_col="fov", cellID_col="cellID", class_col="class", idx_col="idx", drop_cols=[], verbose=False, cpu_use_lightgbm=True, progress_handler = None):
	labels = check_cell_labels(labels, cellTable=cellTable, roi_col=roi_col, cellID_col=cellID_col, class_col=class_col, idx_col=idx_col)
	
	if label_encoder is None:
		label_encoder = LabelEncoder().fit(labels[class_col])
	
	X_comb = drop_cellTable_cols(cellTable.iloc[labels[idx_col], :], drop_cols, drop_area=False)
	y_comb = label_encoder.transform(labels[class_col])
		
	X_train, X_val, y_train, y_val = ct_train_test_split(X_comb, y_comb, n_epochs=n_epochs, labels=labels, val_idxs=val_idxs, val_frac=val_frac, seed=seed, idx_col="idx")
	
	# When requesting to run catboost with gpu but it's not available, switch method to lightgbm for faster traiing.
	task_type = "GPU" if check_gpu() and use_gpu else "CPU"
	if method == 'catboost' and use_gpu and task_type == 'CPU':
		if cpu_use_lightgbm: # changed to False for Nofar
			print("Warning: GPU not available. Switching to LightGBM for faster training.")
			method = 'lightgbm'
		else:
			print("Warning: GPU not available. CatBoost will take significantly longer to train. DISABLED SWITCH: NOT switching to LightGBM for faster training.")

	if method == 'xgboost':
		model, n_epochs = train_xgboost(X_train, y_train, X_val=X_val, y_val=y_val, X_comb=X_comb, y_comb=y_comb, n_epochs=n_epochs, use_gpu=use_gpu, verbose=verbose, progress_handler = progress_handler)
	elif method == 'catboost':
		model, n_epochs = train_catboost(X_train, y_train, X_val=X_val, y_val=y_val, X_comb=X_comb, y_comb=y_comb, n_epochs=n_epochs, use_gpu=use_gpu,  verbose=verbose, progress_handler = progress_handler)
	elif method == 'lightgbm':
		model, n_epochs = train_lightgbm(X_train, y_train, X_val=X_val, y_val=y_val, X_comb=X_comb, y_comb=y_comb, n_epochs=n_epochs, use_gpu=use_gpu,  verbose=verbose , progress_handler = progress_handler)
	elif method == 'rf':
		model, n_epochs = train_rf(X_comb, y_comb, use_gpu=use_gpu, seed=seed, verbose=verbose, progress_handler = progress_handler)
	else:
		raise ValueError(f"Method '{method}' is not supported")
	
	# Add metadata to model
	model.label_encoder = label_encoder
	model.method = method
	model.n_epochs = n_epochs
	model.feature_names = X_comb.columns.tolist()
	
	if to_save_model and save_model_path is not None:
		model_filename = f'{method}_model.pkl'
		model_path = save_model(model, save_model_path, model_filename)
		
	return model, n_epochs


def train_and_predict(labels, cellTable, cellTable_path=None, features=None, methods=['catboost','xgboost'], comb_method="avg", seed=29, to_save_models=False, save_model_path=None, roi_col="fov", cellID_col="cellID", class_col="class", idx_col="idx", write_preds=False, write_probs=False, preds_path=None, label_ID=None, pred_nm_pre=None, suffix=".csv", verbose=False, cpu_use_lightgbm=False, progress_handler=None):
	if progress_handler is not None:
		progress_handler.advance_incremental(diff_value=5, text=f'Initialize training...')
	# Initializes a label encoder and fits it with the unique classes found in labels DataFrame under the specified 'class_col'.
	label_encoder = LabelEncoder().fit(labels[class_col])

	# Number of methods to be used for training and prediction.
	n_methods = len(methods)

	# Pre-allocates lists for storing models, number of epochs, predictions, and probabilities.
	models, n_epochs, preds, probs = [None]*n_methods, [None]*n_methods, [None]*n_methods, [None]*n_methods

	if cellTable is None and cellTable_path is None:
		raise ValueError("cellTable and cellTable_path cannot both be None")
	
	if progress_handler is not None:
		progress_handler.advance_incremental(diff_value=5, text=f'Reading training data...')
	cellTable_training = load_training_data(labels, features, cellTable=cellTable, cellTable_path=cellTable_path, roi_col=roi_col, cellID_col=cellID_col)

	# Loop over each method specified in 'methods'.
	for i in range(n_methods):
		print(f"{methods[i]}")  # Prints the current method being used.
		# progress_handler.think_progress_animate(text=f'Training Classifier {methods[i]}...')
		curr_seed = seed + i  # Adjusts the seed for each method to ensure different initialization.
		print("train")
		if progress_handler is not None and progress_handler.stop_event.is_set():
			return False, None
		# Trains a model using the specified method and parameters, then returns the model and the number of epochs used.
		models[i], n_epochs[i] = train(labels, cellTable_training, method=methods[i], n_epochs='validation', label_encoder=label_encoder, seed=curr_seed, to_save_model=to_save_models, save_model_path=save_model_path, roi_col=roi_col, cellID_col=cellID_col, class_col=class_col, idx_col=idx_col, verbose=verbose, cpu_use_lightgbm=cpu_use_lightgbm, progress_handler = progress_handler)
		print("predict")
		if progress_handler is not None and progress_handler.stop_event.is_set():
			return False, None
		if progress_handler is not None:
			progress_handler.advance_incremental(diff_value=10, text=f'Predicting with Classifier #{i+1}...')
		# Uses the trained model to predict and optionally writes predictions/probabilities to files.
		#preds[i], probs[i] = predict(cellTable, models[i], methods[i], write_preds=write_preds, write_probs=write_probs, preds_path=preds_path, label_ID=label_ID, pred_nm_pre=pred_nm_pre, suffix=suffix)
		preds[i], probs[i] = predict_from_cellTable(models[i], cellTable=cellTable, cellTable_path=cellTable_path, write_preds=write_preds, write_probs=write_probs, preds_path=preds_path, label_ID=label_ID, pred_nm_pre=pred_nm_pre, suffix=suffix)
	
	# Determines if the specified combination method is among the used methods.
	comb_ismem, comb_idx = ismember([comb_method], methods)

	if n_methods == 1:  # If only one method is used, use its results directly.
		y_prob = probs[0]
		y_pred = preds[0]
	elif comb_ismem[0]:  # If the combination method is one of the methods used, use its results directly.
		y_prob = probs[comb_idx[0]]
		y_pred = preds[comb_idx[0]]
	else:  # If the combination method is 'avg', compute the average probability and derive predictions from it.
		y_prob = sum(probs) / n_methods
		y_pred = pd.DataFrame(label_encoder.inverse_transform(np.argmax(y_prob, axis=1)), columns=[class_col])
	if progress_handler is not None:
		progress_handler.advance_incremental(diff_value=5, text=f'Finished Training.')
	# Returns the final predictions, probabilities, and lists of all predictions and probabilities for each method.
	return True, [y_pred, y_prob, preds, probs]


def predict_from_cellTable(model, cellTable=None, cellTable_path=None, roi_col="fov", cellID_col="cellID", write_preds=False, write_probs=False, 
							preds_path=".", label_ID=None, pred_nm_pre=None, suffix=".csv", class_col="class", filename_suffix="_cellTable.parquet"):
	"""
	Predict using a trained model, loading data from cellTable or cellTable_path as needed.

	Parameters
	----------
	model : trained model
		Must have .features attribute with list of required feature names
	cellTable : pd.DataFrame, optional
		Cell table with data to predict on
	cellTable_path : str, optional
		Path to cellTable file or folder of parquet files

	Returns
	-------
	y_pred : pd.DataFrame
		Class predictions
	y_prob : pd.DataFrame
		Class probabilities
	"""
	if cellTable is None and cellTable_path is None:
		raise ValueError("Both cellTable and cellTable_path cannot be None")

	if not hasattr(model, 'feature_names'):
		raise ValueError("Model must have 'feature_names' attribute")

	required_features = model.feature_names
	required_cols = required_features + [roi_col, cellID_col]

	# Check if cellTable has all required features
	if cellTable is not None and isinstance(cellTable, pd.DataFrame) and all(col in cellTable.columns for col in required_features):
		# All features present, predict directly
		return predict(cellTable, model, model.method, write_preds=write_preds, write_probs=write_probs,
							preds_path=preds_path, label_ID=label_ID, pred_nm_pre=pred_nm_pre, suffix=suffix, class_col=class_col)

	# Load from cellTable_path
	elif cellTable_path is not None and os.path.isfile(cellTable_path):
		# Single file - read entire table with only required columns
		cellTable_full = read_table(cellTable_path, columns=required_cols, return_path=False)
		return predict(cellTable_full, model, model.method, write_preds=write_preds, write_probs=write_probs,
						preds_path=preds_path, label_ID=label_ID, pred_nm_pre=pred_nm_pre, suffix=suffix, class_col=class_col)

	elif cellTable_path is not None and os.path.isdir(cellTable_path):
		# Folder of parquets - process each FOV separately
		if cellTable is not None:
			image_names = cellTable[roi_col].unique()
		else:
			# Get all parquet files in folder
			dask_cellTable = read_table(cellTable_path, columns=[roi_col, cellID_col])
			image_names = dask_cellTable[roi_col].unique().compute()
		
		preds_list = []
		probs_list = []
		
		for i, image in enumerate(image_names):
			print(f"Predicting on image {image}... ({i+1} of {len(image_names)})")
			# Read this FOV's cellTable with only required columns
			image_cellTable = read_image_cellTable(cellTable_path, image, filename_suffix=filename_suffix,columns=required_cols)
			# Predict on this FOV
			y_pred, y_prob = predict(image_cellTable, model, model.method, write_preds=False, write_probs=False, class_col=class_col)
			preds_list.append(y_pred)
			probs_list.append(y_prob)
		
		# Concatenate all predictions
		y_pred_combined = pd.concat(preds_list, ignore_index=True)
		y_prob_combined = pd.concat(probs_list, ignore_index=True)
		
		# Write combined results if requested
		if write_preds or write_probs:
			pred_nm_pre = pred_output_nm(model.method, label_ID=label_ID, pred_nm_pre=pred_nm_pre)
			if write_preds:
				write_table(y_pred_combined, preds_path, file_nm=f'{pred_nm_pre}_predictions', suffix=suffix)
			if write_probs:
				write_table(y_prob_combined, preds_path, file_nm=f'{pred_nm_pre}_probabilities', suffix=suffix)
		
		return y_pred_combined, y_prob_combined

	else:
		raise ValueError(f"cellTable_path '{cellTable_path}' is neither a file nor a directory")