import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from hydra.utils import instantiate
import lib.utils.utils as utils

def load_checkpoint(checkpoint_path):
    """
    Load a model checkpoint and handle module prefixes
    
    Args:
        checkpoint_path: Path to the checkpoint directory
        
    Returns:
        Dictionary with model state dict
    """
    checkpoint_path = utils.get_latest_checkpoint(checkpoint_path)
    print(f'loading from checkpoint {checkpoint_path}')
    state_dict = utils.load_state(checkpoint_path)
    loaded_state_dict = {}
    for key, value in state_dict['model'].items():
        if 'module.' in key:
            loaded_state_dict[key[7:]] = value
        else:
            loaded_state_dict[key] = value
    return loaded_state_dict
