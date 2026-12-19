import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import Module, Parameter
from .function import scaled_dot_product_attention

from .utils import rotate_half, genereate_mask

class Linear(Module):
    def __init__(self, in_features: int, out_features: int, 
                 device:torch.device |None = None, dtype : torch.dtype | None = None) ->None:
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.empty(out_features, in_features,
                                dtype = dtype, device = device))
        
        self._reset_params()
        
    def _reset_params(self):
        std = (2 / (self.in_features + self.out_features)) ** 0.5
        nn.init.trunc_normal_(self.weight , mean = 0 , std = std
                                    ,a = -3*std , b = 3*std)
        
    def forward(self,x:torch.tensor) -> Tensor:
        return x @ self.weight.mT
         
class Embedding(Module):
    def __init__(self, num_embeddings : int , embedding_dim : int ,
                 device: torch.device | None = None, dtype : torch.dtype | None = None ):
        super().__init__()
        
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        ## Embeddings : N(0 , 1) at [-3 , 3]
        self.embedding = Parameter(torch.empty(num_embeddings,embedding_dim,
                                   dtype = dtype, device = device))
        self._reset_params()
        
        
    def _reset_params(self):
        return torch.nn.init.trunc_normal_(self.embedding , mean = 0 , std = 1,
                                           a= -3  , b = 3)
    
    def forward(self, token_ids : Tensor) -> torch.Tensor:
        wanna_lookup = (*token_ids.shape, self.embedding_dim)
        return self.embedding[token_ids.flatten() , :].reshape(wanna_lookup)
    
class RMSNorm(Module):
    ## TODO : RMSNorm vs LayerNorm vs BatchNorm and .sum()
    def __init__ (self, d_model:int, eps: float = 1e-5,  
                  device: torch.device | None = None, dtype:torch.dtype | None = None ):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        
        self.weight = Parameter(torch.empty(self.d_model,dtype = dtype ,device = device))
        self._reset_params()
                
    def _reset_params(self):
        return torch.nn.init.trunc_normal_(self.weight, 1)
        
    def forward(self , x : torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype 
        x = x.to(torch.float32)
        RMSx = ((x * x).sum(-1, keepdim = True)/ self.d_model + self.eps) ** 0.5
        return (x/ RMSx).to(in_dtype) * self.weight
        
class  RotaryPositionalEmbedding(Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device : torch.device | None = None ) :
        super().__init__()
        self.theta = theta
        self.in_features = d_k
        self.max_seq_len = max_seq_len
        
        ideal_i = torch.arange(self.max_seq_len , dtype = torch.float32, device= device).unsqueeze(-1)
        
        inv_freq = self.theta ** (torch.arange(0, self.in_features , 2  , 
                                               dtype = torch.float32, device = device)/ -self.in_features).unsqueeze(-1)
        inv_freq = inv_freq.expand(-1 ,2).reshape(1, self.in_features)
        
        angle = ideal_i @ inv_freq
        
        cos = angle.cos()
        sin = angle.sin()
        
        self.register_buffer("sin" , sin , persistent=False)
        self.register_buffer("cos" , cos , persistent= False)
        
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        input_dtype = x.dtype
        if token_positions  is None :
            token_positions = torch.arange(x.shape[-2], device=x.device)
        cos ,sin = self.cos[token_positions, :] , self.sin[token_positions, :]
        return (x * cos + rotate_half(x) * sin) .to(input_dtype)
    
    
class MultiheadSelfAttention(Module):
    def __init__(self,
        embed_dim: int,
        num_heads: int,
        theta: float | None = None,
        max_seq_len: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,):
        
        super().__init__()
        assert embed_dim % num_heads == 0 ,"NumError"
        
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // num_heads
        self.theta = theta
        self.max_seq_len = max_seq_len
        self.rotery_embed = None 
        
        self.Q_proj = Linear(embed_dim , embed_dim, device=device, dtype= dtype)
        self.K_proj = Linear(embed_dim , embed_dim, device=device, dtype= dtype)
        self.V_proj = Linear(embed_dim , embed_dim, device=device, dtype= dtype)
        self.W_proj = Linear(embed_dim , embed_dim, device=device, dtype= dtype)
        
        if theta is not None and max_seq_len is not None:
            self.rotery_embed = RotaryPositionalEmbedding(
                theta=theta , d_k = self.head_dim ,
                max_seq_len= self.max_seq_len, device=device
            )
        
    def _reset_params(self):
        self.Q_proj._reset_params()
        self.K_proj._reset_params()
        self.V_proj._reset_params()
        self.W_proj._reset_params()
            
    def trans_head_shape(self, x:Tensor):
         ## if QKV shape is (batch_size, squen_len, d_v)
        """
        输入: (batch_size, seq_len, d_model)
        输出: (batch_size * num_heads, seq_len, head_dim)
        """
        batch_size, seq_len, d_model = x.shape

        x = x.reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        x = x.permute(0, 2, 1, 3)  # (batch, heads, seq, head_dim)
        return x.reshape(batch_size * self.num_heads, seq_len, self.head_dim)
        
        
    def trans_back_shape(self, x:Tensor):
        seq_len, d_model = x.shape[-2:]
        x= x.reshape(-1 , self.num_heads, seq_len, self.head_dim)
        x= x.permute(0, 2, 1, 3)
        batch_size = x.shape[0]
        return x.reshape(batch_size, seq_len, -1)
            
    def forward(self, x:Tensor, token_positions: torch.Tensor | None = None):
        query = self.trans_head_shape(self.Q_proj(x))
        key = self.trans_head_shape(self.K_proj(x))
        value = self.trans_head_shape(self.V_proj(x))
        if self.rotery_embed is not None:
            query, key = self.rotery_embed(query,token_positions), self.rotery_embed(key, token_positions)
               
        seq_len = query.shape[-2]   
        causal_mask = genereate_mask(seq_len , device=x.device)
        
        score = scaled_dot_product_attention(query, key, value ,causal_mask)
        out = self.trans_back_shape(score)
        out = self.W_proj(out)
        return out
            

            
            
            
        