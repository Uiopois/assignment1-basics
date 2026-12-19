import torch
from torch import Tensor
import math
from collections.abc import Iterable
import numpy as np
import numpy.typing as npt
import os 
import typing 


def rotate_half(x:Tensor) -> Tensor :
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    return torch.stack((-x_odd , x_even),dim=-1).reshape(*x.shape)
    
def genereate_mask(seq_len : int, device : torch.device | None = None):
    mask = torch.ones((seq_len, seq_len), device= device, dtype= torch.bool)
    mask = mask.tril(0)
    return mask 

def get_lr_cosine_schedule(t: int, lr_max: float, lr_min: float, t_warmup: int, t_cosine: int) -> float:
    if t < t_warmup:
        lr = lr_max * t / t_warmup
    elif t_warmup <= t <= t_cosine:
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * (t - t_warmup) / (t_cosine - t_warmup)))
    else:
        lr = lr_min
    return lr


@torch.no_grad()
def gradient_clipping(params: Iterable[torch.nn.Parameter], max_norm: float, eps=1e-6) -> None:
    grads: tuple = tuple(p.grad for p in params if p.grad is not None)
    square_sum = torch.tensor(0.0, device=grads[0].device)

    for g in grads:
        square_sum += torch.sum(g**2)
    norm_all = square_sum.sqrt()
    if norm_all > max_norm:
        clip_coef = max_norm / (norm_all + eps)
        for g in grads:
            g.mul_(clip_coef)
            
            
def date_loader(dataset: npt.NDArray, batch_size: int,
                context_length : int, device : torch.device | None = None):
    
    max_start_sample = dataset.shape[0] - context_length + 1
    start_indices = np.random.randint(0, max_start_sample -1 , size=batch_size)
    
    x_batch = np.stack([dataset[i : i+context_length] for i in start_indices])
    y_batch = np.stack([dataset[i+1 : i+1+context_length] for i in start_indices])
    x_tensor = torch.tensor(x_batch, device=device, dtype=torch.long)
    y_tensor = torch.tensor(y_batch, device=device, dtype=torch.long)
    return x_tensor, y_tensor

def save_checkpoint(model: torch.nn.Module , optimizer: torch.optim.Optimizer , iteration: int  , 
                    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]):
    states = {
        "model_state" : model.state_dict(),
        "optim_state" : optimizer.state_dict(),
        "iteration" : iteration
    }
    torch.save(states, out)
    
def load_checkpoint(src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
                    model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer | None = None):
    states = torch.load(src)
    model.load_state_dict(states["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(states["optim_state"])
    iteration = states["iteration"]
    return iteration


load_batch = date_loader
    
