"""
Helpers for distributed training.
"""

import io
import os
import socket

import blobfile as bf
import torch as th
import torch.distributed as dist

# Remove MPI imports and use simple defaults
GPUS_PER_NODE = 8
SETUP_RETRY_COUNT = 3


def setup_dist():
    """
    Setup a fake distributed process group for single-node operation.
    """
    if dist.is_available() and not dist.is_initialized():
        # Initialize with a single process
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")

        # Use nccl if GPU available, otherwise gloo
        backend = "nccl" if th.cuda.is_available() else "gloo"

        try:
            dist.init_process_group(
                backend=backend,
                rank=0,
                world_size=1,
            )
        except:
            # If distributed init fails, continue without it
            pass


def dev():
    """
    Get the device to use for torch.distributed.
    """
    if th.cuda.is_available():
        return th.device(f"cuda")
    return th.device("cpu")


def load_state_dict(path, **kwargs):
    """
    Load a PyTorch file without MPI coordination.
    """
    return th.load(path, **kwargs)


def sync_params(params):
    """
    Synchronize a sequence of Tensors across ranks from rank 0.
    """
    # No-op for single process
    pass


def _find_free_port():
    """
    Find a free port for distributed training.
    """
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        s.listen(1)
        port = s.getsockname()[1]
    return port
