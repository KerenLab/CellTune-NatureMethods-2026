import os
import warnings
from natsort import natsorted, ns


def matches_any_pattern(name, patterns):
    """
    Check if a given name contains any pattern as a substring.
    
    Parameters:
        name (str): The name to check.
        patterns (list of str): A list of patterns to match against.
    
    Returns:
        bool: True if the name matches any pattern, False otherwise.
    """
    if isinstance(patterns, str):
        patterns = [patterns]  # Convert single string to a list
    
    return any(pattern in name for pattern in patterns)

def ensure_list(items, sort=False):
    """Ensure the input items are a list. If not a list or set or object with tolist method, 
    returns a single-item list. 
    If sort is True, it will return a sorted list."""
    if items is None:
        return []
    if hasattr(items, 'tolist'):
        items = items.tolist()
    if isinstance(items, set):
        items = list(items)
    if not isinstance(items, list):
        items = [items]
    return natsorted(items, alg=ns.IGNORECASE) if sort else items