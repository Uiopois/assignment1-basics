import torch
from torch import Tensor


def softmax(x: Tensor, dim: int = -1):
    x_temp = x - torch.amax(x, dim=dim, keepdim=True)
    exp = x_temp.exp()
    return exp / exp.sum(dim=dim, keepdim=True)

def scaled_dot_product_attention(query : Tensor , key : Tensor, value : Tensor ,attn_mask : Tensor ):
    #  keys and queries of shape (batch_size, ..., seq_len, d_k) and values of shape (batch_size, ..., seq_len, d_v),
    d_k = key.shape[-1]
    seq_len_k = key.shape[-2]
    seq_len_q = query.shape[-2]
    
    score = (query @ key.mT) / d_k ** 0.5
    
    if attn_mask is not None:
        assert attn_mask.dtype is torch.bool ,"TypeError"
        assert attn_mask.shape[-2:] == (seq_len_q, seq_len_k), "ShpaeError"
        
        score = torch.where(attn_mask , score , torch.full_like(score , -torch.inf))
        
    return  softmax(score) @ value

def cross_entropy_loss(logits: Tensor , target:Tensor) -> Tensor:
    logits = logits.float()
    logits = logits - logits.amax(-1 , keepdim=True)
    target = target.unsqueeze(-1).to(torch.int64)
    
    loss = -torch.gather(logits, -1, target) + torch.log(torch.exp(logits).sum(-1, keepdim=True))
    return loss.mean()

def SiLU(x: Tensor):
    return x * torch.sigmoid(x)