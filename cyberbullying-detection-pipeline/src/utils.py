"""
Shared Utility Functions
Helper functions for reproducibility and file management
"""

import numpy as np
import random
import os
from datetime import datetime


def set_random_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility across all libraries.
    
    This ensures that random operations (train-test split, weight initialization,
    etc.) produce identical results when run with the same seed.
    
    Args:
        seed: Random seed value (default: 42)
        
    Example:
        >>> set_random_seed(42)
        >>> # Now all random operations will be reproducible
    """
    np.random.seed(seed)
    random.seed(seed)
    # Note: For sklearn operations, pass random_state parameter explicitly


def create_timestamp() -> str:
    """
    Generate timestamp string for file naming.
    
    Returns:
        Timestamp string in format YYYYMMDD_HHMMSS
        
    Example:
        >>> timestamp = create_timestamp()
        >>> print(timestamp)
        '20240115_143022'
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_directory_exists(path: str) -> None:
    """
    Create directory if it doesn't exist.
    
    Args:
        path: Directory path to create
        
    Example:
        >>> ensure_directory_exists('models')
        >>> # Directory 'models' now exists
    """
    os.makedirs(path, exist_ok=True)
