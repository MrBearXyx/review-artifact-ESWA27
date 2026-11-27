"""Explicit random streams and checkpoint provenance for revision runs."""
from contextlib import contextmanager
import hashlib
import json
import random

import numpy as np
import torch


def derived_seed(seed, *parts):
    payload = json.dumps([int(seed), *[str(part) for part in parts]], separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big') % (2**63 - 1)


@contextmanager
def isolated_rng(seed, cuda_devices=()):
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    with torch.random.fork_rng(devices=list(cuda_devices)):
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.random.default_generator.manual_seed(seed)
        for device in cuda_devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


@contextmanager
def isolated_torch_generator(generator):
    """Run stochastic torch modules on a private stream, restoring the main one.

    Dropout has no generator argument. Swapping its device's default stream
    lets the auxiliary branch use the same checkpointed stream as its noise.
    The CPU stream is also restored by fork_rng when the model runs on CUDA.
    """
    device = generator.device
    # CUDA generators created with device='cuda' can retain index=None even
    # after initialization. fork_rng requires a concrete logical device index.
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    devices = [device.index] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        if device.type == 'cuda':
            torch.cuda.set_rng_state(generator.get_state(), device=device)
        else:
            torch.set_rng_state(generator.get_state())
        try:
            yield
        finally:
            state = torch.cuda.get_rng_state(device) if device.type == 'cuda' else torch.get_rng_state()
            generator.set_state(state)


def unwrap_model(model):
    return model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model


class RevisionRandomState:
    """Save main stochastic training streams plus the separate DNPOS stream."""
    def __init__(self, model):
        self.model = unwrap_model(model)

    def state_dict(self):
        state = {'python': random.getstate(), 'numpy': np.random.get_state(),
                 'torch': torch.get_rng_state()}
        if torch.cuda.is_initialized():
            state['cuda'] = torch.cuda.get_rng_state_all()
        generator = getattr(self.model, '_dnpos_generator', None)
        if generator is not None:
            state['dnpos'] = generator.get_state()
        return state

    def load_state_dict(self, state):
        random.setstate(state['python'])
        np.random.set_state(state['numpy'])
        torch.set_rng_state(state['torch'].cpu())
        if 'cuda' in state:
            torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])
        if 'dnpos' in state:
            self.model._dnpos_generator.set_state(state['dnpos'].cpu())


def common_state_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        if '.box_pos_embed.' in name:
            continue
        if not torch.is_tensor(value):
            raise ValueError(f'Unexpected non-tensor model state: {name}')
        data = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(data.dtype), list(data.shape)]).encode())
        digest.update(data.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
