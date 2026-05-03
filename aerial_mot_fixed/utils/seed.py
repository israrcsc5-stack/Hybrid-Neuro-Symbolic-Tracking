"""
Seed Utility for Reproducibility
Ensures deterministic behavior across runs.
"""

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """
    Set random seeds for reproducibility across all libraries.
    
    This function sets seeds for Python's random module, NumPy, and PyTorch,
    ensuring that random operations produce the same results across runs.
    When deterministic=True, it also configures PyTorch to use deterministic
    algorithms, though this may reduce performance.
    
    Args:
        seed: The seed value to use (default: 42)
        deterministic: If True, enable fully deterministic behavior.
                      This may reduce performance but ensures exact reproducibility.
    
    Note:
        For complete reproducibility, you should also:
        - Use the same hardware (GPU model)
        - Use the same PyTorch/CUDA versions
        - Set PYTHONHASHSEED environment variable
    """
    # Set Python's random seed
    random.seed(seed)
    
    # Set environment variable for hash seed (affects dict ordering in some cases)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    # Set NumPy seed
    np.random.seed(seed)
    
    # Set PyTorch seeds
    torch.manual_seed(seed)
    
    # Set CUDA seeds if available
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU
    
    # Configure deterministic behavior
    if deterministic:
        # Use deterministic algorithms where possible
        torch.backends.cudnn.deterministic = True
        
        # Disable cuDNN auto-tuner (which finds the fastest algorithms)
        # This is needed for determinism but reduces performance
        torch.backends.cudnn.benchmark = False
        
        # PyTorch 1.8+ has a stricter deterministic mode
        if hasattr(torch, 'use_deterministic_algorithms'):
            try:
                # warn_only=True allows operations without deterministic implementations
                # to proceed with a warning rather than an error
                torch.use_deterministic_algorithms(True, warn_only=True)
            except TypeError:
                # Older PyTorch versions don't have warn_only
                torch.use_deterministic_algorithms(True)
    else:
        # Enable benchmark mode for better performance (but non-deterministic)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False


def get_seed_info() -> dict:
    """
    Get information about current random state.
    Useful for debugging reproducibility issues.
    
    Returns:
        Dictionary containing seed-related information
    """
    info = {
        'python_hash_seed': os.environ.get('PYTHONHASHSEED', 'not set'),
        'torch_initial_seed': torch.initial_seed(),
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cuda_available': torch.cuda.is_available(),
    }
    
    if torch.cuda.is_available():
        info['cuda_device'] = torch.cuda.get_device_name(0)
        info['cuda_version'] = torch.version.cuda
    
    return info
