"""Optimized ismember function for large datasets with proper type handling."""

import numpy as np
import pandas as pd
from typing import Tuple, Union, Optional

def ismember(
    a_vec: Union[np.ndarray, pd.Series, pd.DataFrame, list],
    b_vec: Union[np.ndarray, pd.Series, pd.DataFrame, list],
    method: Optional[str] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fast MATLAB-equivalent ismember function with proper NaN/categorical handling.
    
    Parameters
    ----------
    a_vec : array-like
        Input array to search for
    b_vec : array-like
        Reference array to search in
    method : {None, 'rows', 'elementwise'}, optional
        None: Element-wise comparison (1D arrays)
        'rows': Row-wise matrix comparison
        'elementwise': Element-by-element for each row
    
    Returns
    -------
    Iloc : np.ndarray
        Boolean array indicating which elements/rows of a are in b
    idx : np.ndarray
        Indices in b for each matching element/row in a
    
    Examples
    --------
    #>>> a = np.array([1, 2, 3, np.nan])
    #>>> b = np.array([4, 1, 2, np.nan])
    #>>> Iloc, idx = ismember(a, b)
    #>>> Iloc
    #array([True, True, False, True])
    #>>> idx
    #array([1, 2, -1, 3])  # -1 indicates no match
    """
    if method is None:
        return _ismember_1d(a_vec, b_vec)
    elif method == 'rows':
        return _ismember_rows(a_vec, b_vec)
    elif method == 'elementwise':
        return _ismember_elementwise(a_vec, b_vec)
    else:
        raise ValueError(f"Unknown method: {method}")


def _ismember_1d(a_vec, b_vec) -> Tuple[np.ndarray, np.ndarray]:
    """Fast 1D element-wise ismember using pandas (handles NaN, categoricals)."""
    # Convert to pandas Series for optimal performance and NaN handling
    if not isinstance(a_vec, pd.Series):
        a_vec = pd.Series(a_vec)
    if not isinstance(b_vec, pd.Series):
        b_vec = pd.Series(b_vec)
    
    # Handle categorical dtype
    if pd.api.types.is_categorical_dtype(a_vec):
        a_vec = a_vec.astype(a_vec.cat.categories.dtype)
    if pd.api.types.is_categorical_dtype(b_vec):
        b_vec = b_vec.astype(b_vec.cat.categories.dtype)
    
    # Create lookup dictionary for b with indices
    # Use pandas' indexing which properly handles NaN
    b_unique = b_vec.drop_duplicates()
    b_dict = pd.Series(b_unique.index.values, index=b_unique.values)
    
    # For NaN handling: pandas treats NaN specially in index
    # We need to handle NaN separately
    has_nan_in_b = b_vec.isna().any()
    
    # Map a values to b indices
    idx_map = a_vec.map(b_dict)
    
    # Handle NaN: if b has NaN and a has NaN, they should match
    if has_nan_in_b:
        nan_idx_in_b = b_vec[b_vec.isna()].index[0]
        idx_map = idx_map.fillna(pd.Series(
            np.where(a_vec.isna(), nan_idx_in_b, -1),
            index=a_vec.index
        ))
    else:
        idx_map = idx_map.fillna(-1)
    
    # Create boolean mask
    Iloc = (idx_map != -1).values
    idx = idx_map[Iloc].values.astype(int)
    
    return Iloc, idx


def _ismember_rows(a_vec, b_vec) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fast row-wise ismember using pandas merge.
    Much faster than the original implementation for large datasets.
    """
    # Convert to DataFrames
    if not isinstance(a_vec, pd.DataFrame):
        a_vec = pd.DataFrame(a_vec)
    if not isinstance(b_vec, pd.DataFrame):
        b_vec = pd.DataFrame(b_vec)
    
    # Ensure column names match
    if list(a_vec.columns) != list(b_vec.columns):
        b_vec.columns = a_vec.columns
    
    # Handle categorical columns
    for col in a_vec.columns:
        if pd.api.types.is_categorical_dtype(a_vec[col]):
            a_vec[col] = a_vec[col].astype(a_vec[col].cat.categories.dtype)
        if pd.api.types.is_categorical_dtype(b_vec[col]):
            b_vec[col] = b_vec[col].astype(b_vec[col].cat.categories.dtype)
    
    # Add original indices to track positions
    a_indexed = a_vec.reset_index(drop=True).reset_index()
    a_indexed.columns = ['_a_idx'] + list(a_vec.columns)
    
    b_indexed = b_vec.drop_duplicates().reset_index(drop=True).reset_index()
    b_indexed.columns = ['_b_idx'] + list(b_vec.columns)
    
    # Merge to find matches (much faster than concatenate + unique)
    merged = a_indexed.merge(
        b_indexed,
        on=list(a_vec.columns),
        how='left'
    )
    
    # Create output arrays
    Iloc = merged['_b_idx'].notna().values
    
    # Get indices of matches in b
    matched = merged[Iloc]
    idx = matched['_b_idx'].values.astype(int)
    
    return Iloc, idx


def _ismember_elementwise(a_vec, b_vec) -> Tuple[tuple, tuple]:
    """Element-wise comparison for each row position."""
    # Convert to arrays
    if not isinstance(a_vec, np.ndarray):
        a_vec = np.array(a_vec)
    if not isinstance(b_vec, np.ndarray):
        b_vec = np.array(b_vec)
    
    # Ensure 2D
    if a_vec.ndim == 1:
        a_vec = a_vec.reshape(-1, 1)
    if b_vec.ndim == 1:
        b_vec = b_vec.reshape(-1, 1)
    
    # Pad b_vec if needed
    if a_vec.shape[0] > b_vec.shape[0]:
        pad_rows = a_vec.shape[0] - b_vec.shape[0]
        b_vec = np.vstack([
            b_vec,
            np.full((pad_rows, b_vec.shape[1]), np.nan)
        ])
    
    # Convert to DataFrame for row-wise operations
    a_df = pd.DataFrame(a_vec)
    b_df = pd.DataFrame(b_vec)
    
    # Process each row pair
    results = []
    for (_, a_row), (_, b_row) in zip(a_df.iterrows(), b_df.iterrows()):
        iloc, idx = _ismember_1d(a_row.values, b_row.values)
        results.append((iloc, idx))
    
    # Unzip results
    Iloc, idx = zip(*results)
    
    return Iloc, idx

