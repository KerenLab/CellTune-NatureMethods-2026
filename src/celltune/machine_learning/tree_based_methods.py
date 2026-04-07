import subprocess
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder

import xgboost as xgb
from catboost import CatBoostClassifier
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier

from celltune.tables import write_table

PROGRESS_INCREMENT = 15

def check_gpu():
	""" Checks if a GPU is available."""
	try:
		output = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
		return True if output else False
	except:
		return False	

def train_xgboost(X_train, y_train, X_val=None, y_val=None, X_comb=None, y_comb=None, n_epochs="validation", use_gpu=True, lr=0.1, early_stopping_rounds=20, default_epochs=1000, tree_method='hist', eval_metric = None, verbose=False, progress_handler = None):
	if len(np.unique(y_train)) == 2:
		eval_metric = "logloss"
	else:
		eval_metric = "mlogloss"
	device = "cuda" if check_gpu() and use_gpu else "cpu"
	if use_gpu and device == 'cpu':
		print("Warning: GPU not available, using CPU instead.")
	
	if n_epochs == "validation":
		if progress_handler is not None:
			progress_handler.advance_incremental(diff_value=PROGRESS_INCREMENT, text=f'Training Classifier XGBoost...')
		if any(var is None for var in [X_val, y_val, X_comb, y_comb]):
			raise ValueError("X_val, y_val, X_comb, y_comb must all be provided for validation")
		eval_set=[(X_train, y_train), (X_val, y_val)]
		model = xgb.XGBClassifier(n_estimators=default_epochs, device=device, learning_rate=lr, tree_method=tree_method, early_stopping_rounds=early_stopping_rounds, eval_metric=eval_metric)
		model.fit(X_train, y_train, eval_set=eval_set, verbose=verbose)
		model, n_epochs = train_xgboost(X_comb, y_comb, n_epochs=round(model.best_iteration)+1, use_gpu=use_gpu, lr=lr, early_stopping_rounds=early_stopping_rounds, default_epochs=default_epochs, tree_method=tree_method, eval_metric=eval_metric, verbose=verbose, progress_handler = progress_handler)
	else:
		if progress_handler is not None:
			progress_handler.advance_incremental(diff_value=PROGRESS_INCREMENT, text=f'Training Classifier XGBoost...')
		if not isinstance(n_epochs, int):
			raise ValueError('n_epochs must be integer or "validation"')
		eval_set = [(X_train, y_train)]
		model = xgb.XGBClassifier(n_estimators=n_epochs, device=device, learning_rate=lr, tree_method=tree_method, early_stopping_rounds=early_stopping_rounds, eval_metric=eval_metric)
		model.fit(X_train, y_train, eval_set=eval_set, verbose=verbose)
		model.feature_names_ = model.feature_names_in_ # required to be the same name as catboost features attribute
	return model, n_epochs


def train_catboost(X_train, y_train, X_val=None, y_val=None, X_comb=None, y_comb=None, n_epochs="validation", use_gpu=True, lr=0.1, early_stopping_rounds=20, default_epochs=10000, verbose=False, progress_handler = None):
	
	task_type = "GPU" if check_gpu() and use_gpu else "CPU"
	if use_gpu and task_type == "CPU":
		print("Warning: GPU not available, using CPU instead.")
	
	if n_epochs == "validation":
		if progress_handler is not None:
			progress_handler.advance_incremental(diff_value=PROGRESS_INCREMENT, text=f'Training Classifier CatBoost...')
		if any(var is None for var in [X_val, y_val, X_comb, y_comb]):
			raise ValueError("X_val, y_val, X_comb, y_comb must all be provided for validation")
		eval_set=[(X_val, y_val)]
		model = CatBoostClassifier(iterations=default_epochs, learning_rate=lr, task_type=task_type, early_stopping_rounds=early_stopping_rounds, allow_writing_files=False)
		model.fit(X_train, y_train, eval_set=eval_set, verbose=verbose)
		model, n_epochs = train_catboost(X_comb, y_comb, n_epochs=round(model.tree_count_), use_gpu=use_gpu, lr=lr, early_stopping_rounds=early_stopping_rounds, default_epochs=default_epochs, verbose=verbose, progress_handler = progress_handler)
	else:
		if progress_handler is not None:
			progress_handler.advance_incremental(diff_value=PROGRESS_INCREMENT, text=f'Training Classifier CatBoost...')
		if not isinstance(n_epochs, int):
			raise ValueError('n_epochs must be integer or "validation"')
		eval_set = [(X_train, y_train)]
		model = CatBoostClassifier(iterations=n_epochs, learning_rate=lr, task_type=task_type, allow_writing_files=False)
		model.fit(X_train, y_train, eval_set=eval_set, verbose=verbose)
	return model, n_epochs


def train_lightgbm(X_train, y_train, X_val=None, y_val=None, X_comb=None, y_comb=None, n_epochs="validation", use_gpu=False, lr=0.05, early_stopping_rounds=20, default_epochs=1000, min_split_gain=10, verbose=False, progress_handler = None):
	if use_gpu:
		print("Warning: GPU support for lightgbm not supported, using CPU instead.")

	num_classes = len(np.unique(y_train))
	if num_classes == 2:
		eval_metric = "binary_logloss"
		model_params = {
			"n_estimators": default_epochs,
			"learning_rate": lr,
			"min_split_gain": min_split_gain,
			"verbosity": 1 if verbose else -1,
		}
	else:
		eval_metric = "multi_logloss"
		model_params = {
			"n_estimators": default_epochs,
			"learning_rate": lr,
			"min_split_gain": min_split_gain,
			"num_class": num_classes,
			"verbosity": 1 if verbose else -1,
		}
	
	if n_epochs == "validation":
		if progress_handler is not None:
			progress_handler.advance_incremental(diff_value=PROGRESS_INCREMENT, text=f'Training Classifier LightGBM...')
		if any(var is None for var in [X_val, y_val, X_comb, y_comb]):
			raise ValueError("X_val, y_val, X_comb, y_comb must all be provided for validation")
		eval_set=[(X_train, y_train), (X_val, y_val)]
		model = lgb.LGBMClassifier(**model_params)
		model.fit(X_train, y_train, eval_set=eval_set, eval_metric=eval_metric, callbacks=[lgb.early_stopping(early_stopping_rounds)])
		model, n_epochs = train_lightgbm(X_comb, y_comb, n_epochs=round(model.best_iteration_)+1, use_gpu=use_gpu, lr=lr, early_stopping_rounds=early_stopping_rounds, default_epochs=default_epochs, min_split_gain=min_split_gain, verbose=verbose, progress_handler = progress_handler)
	else:
		if progress_handler is not None:
			progress_handler.advance_incremental(diff_value=PROGRESS_INCREMENT, text=f'Training Classifier LightGBM...')
		if not isinstance(n_epochs, int):
			raise ValueError('n_epochs must be integer or "validation"')
		eval_set = [(X_train, y_train)]
		model = lgb.LGBMClassifier(**model_params)
		model.fit(X_train, y_train, eval_set=eval_set, eval_metric=eval_metric)
		model.feature_names_ = model.feature_name_ # required to be the same name as catboost features attribute
	return model, n_epochs


def train_rf(X_train, y_train, use_gpu=False, seed=29, max_depth=100, eval_metric='log_loss', verbose=False, progress_handler = None):
	if use_gpu:
		print("Warning: GPU support for rf not supported, using CPU instead.")
	if progress_handler is not None:
		progress_handler.advance_incremental(diff_value=PROGRESS_INCREMENT*2, text=f'Training Classifier Random Forest...')
	model = RandomForestClassifier(max_depth=max_depth, criterion=eval_metric, random_state=seed)
	model.fit(X_train, y_train)
	n_epochs = None
	model.feature_names_ = model.feature_names_in_ # required to be the same name as catboost features attribute
	return model, n_epochs

	
def pred_output_nm(method, label_ID=None, pred_nm_pre=None):
    if pred_nm_pre is None:
        if isinstance(label_ID, int):
            pred_nm_pre = f'train_{label_ID}_{method}'
        elif isinstance(label_ID, str):
            pred_nm_pre = f'{label_ID}_{method}'
        # If label_ID is not an integer or string, raise an error because no valid label_ID or prefix was provided.
        else:
            raise ValueError(f"label_ID = '{label_ID}' is not integer nor string and no prediction name prefix was given.")
    # Return the constructed or provided prediction name prefix.
    return pred_nm_pre

def predict(X_predict, model, method, n_epochs=None, write_preds=False, write_probs=False, preds_path=".", label_ID=None, pred_nm_pre=None, suffix=".csv", class_col="class"):
    # Checks if the method is one of the specified machine learning algorithms.
    if method in ['xgboost', 'lightgbm', 'rf']:  # Handles predictions for XGBoost, LightGBM, and Random Forest
        y_prob = model.predict_proba(X_predict[model.feature_names_]).astype(np.float16)  # Get probability estimates for each class
        y_pred = model.predict(X_predict[model.feature_names_])  # Get class predictions
    elif method == 'catboost':  # Special case for CatBoost
        y_prob = model.predict_proba(X_predict[model.feature_names_]).astype(np.float16)
        y_pred = model.predict(X_predict[model.feature_names_]).flatten()  # Flatten is used because CatBoost returns a 2D array
    else:
        raise ValueError(f"method '{method}' is not supported.")
    
    # If the model has a label encoder and it's an instance of LabelEncoder, use it to transform labels.
    if hasattr(model, "label_encoder") and isinstance(model.label_encoder, LabelEncoder):
        # Convert probability predictions to a DataFrame with columns corresponding to class labels.
        y_prob = pd.DataFrame(y_prob, columns=model.label_encoder.classes_.tolist())
        # Convert numeric predictions back to original class labels.
        y_pred = pd.DataFrame(model.label_encoder.inverse_transform(y_pred), columns=[class_col])
    else:
        # Create DataFrames from predictions without label transformation if no label_encoder is found.
        y_prob = pd.DataFrame(y_prob)
        y_pred = pd.DataFrame(y_pred, columns=[class_col])
    
    # Check if predictions or probabilities should be written to files.
    if write_preds or write_probs:
        # Generate a filename prefix if not provided, potentially based on method and label ID.
        pred_nm_pre = pred_output_nm(method, label_ID=label_ID, pred_nm_pre=pred_nm_pre)
        if write_preds:
            # Writes the prediction DataFrame to a CSV file.
            write_table(y_pred, preds_path, file_nm=f'{pred_nm_pre}_predictions', suffix=suffix)
        if write_probs:
            # Writes the probability DataFrame to a CSV file.
            write_table(y_prob, preds_path, file_nm=f'{pred_nm_pre}_probabilities', suffix=suffix)
    
    # Return the predictions and probabilities as DataFrames.
    return y_pred, y_prob

