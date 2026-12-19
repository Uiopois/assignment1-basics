import torch 
from torch import Tensor, nn
from .basic import Linear

from .function import softmax
from .basic import Embedding, Linear, MultiheadSelfAttention, RMSNorm

class SwiGLU(nn.Module):
    ## Autally this is a FFN with SwiGLU
    def __init__(self, in_features : int , ff_features :int, 
                 device : torch.device | None = None , dtype : torch.dtype | None = None):
        super().__init__()
        self.d_model = in_features
        self.d_ff = ff_features
        self.linear1 = Linear(
            self.d_model,
            self.d_ff,
            device=device,
            dtype=dtype,
        )
        
        self.linear2 = Linear(
                    self.d_ff,
                    self.d_model,
                    device=device,
                    dtype=dtype,
                )
        self.linear3 = Linear(
                    self.d_model,
                    self.d_ff,
                    device=device,
                    dtype=dtype,
                )
    def _reset_params(self):
        self.linear1._reset_params()
        self.linear2._reset_params()
        self.linear3._reset_params()
        
    def forward(self, x:Tensor):
        gate = self.linear1(x)
        gate = gate * torch.sigmoid(gate)
        value = self.linear3(x)
        return self.linear2(gate * value)
    
    
    
class transformer_block(nn.Module):
    #  d_model : Dimensionality of the Transformer block inputs.
    # d_ff: int Dimensionality of the position-wise feed-forward inner layer.
    
    def __init__(self, d_model: int, d_ff: int, num_heads: int,
                 max_seq_len: int, theta: float,
                 device: torch.device | None = None, dtype: torch.dtype | None = None,
    ):
        super().__init__()
        factory_kawrgs = {"device" : device, "dtype" : dtype}
        self.norm1 = RMSNorm(d_model = d_model , **factory_kawrgs)
        self.MHA = MultiheadSelfAttention(d_model, num_heads, theta, max_seq_len ,**factory_kawrgs)
        self.norm2 = RMSNorm(d_model = d_model , **factory_kawrgs)
        self.FFN = SwiGLU(d_model, d_ff, **factory_kawrgs)
        
    def forward(self, x: Tensor) -> Tensor:
        x = self.MHA(self.norm1(x)) + x
        x = self.FFN(self.norm2(x)) + x
        return x
        
        
class transformer_lm(nn.Module):
    def __init__( self, vocab_size: int, context_length: int, num_layers: int,
        d_model: int, d_ff: int,  num_heads: int,
        theta: float, device: torch.device | None = None, dtype: torch.dtype | None = None, ):
         super().__init__()
         factory_kawrgs = {"device": device, "dtype": dtype}
         
         self.embed = Embedding(vocab_size, d_model, **factory_kawrgs)
         self.layers = nn.ModuleList()
         for _ in range(num_layers):
                self.layers.append(
                    transformer_block(d_model, d_ff, num_heads,
                                     context_length, theta, **factory_kawrgs))
         self.post_norm = RMSNorm(d_model , **factory_kawrgs)
         self.lm_head = Linear(d_model, vocab_size, **factory_kawrgs)
         
    def _reset_params(self):
        self.lm_head._reset_params()
        
    def forward(self, x:Tensor):
        embeds = self.embed(x)
        for layer in self.layers:
            embeds = layer(embeds)
        embeds = self.post_norm(embeds)
        scores = self.lm_head(embeds)
        return scores


TransformerBlock = transformer_block


class TransformerLM(transformer_lm):
    """Compatibility wrapper using the handout's class name and kwargs."""

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        hidden_dim: int,
        inner_dim: int,
        num_heads: int,
        theta: float,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__(
            vocab_size=vocab_size,
            context_length=context_length,
            num_layers=num_layers,
            d_model=hidden_dim,
            d_ff=inner_dim,
            num_heads=num_heads,
            theta=theta,
            device=device,
            dtype=dtype,
        )

    @classmethod
    def from_config(cls, config) -> "TransformerLM":
        model_config = config.model
        return cls(
            vocab_size=model_config.vocab_size,
            context_length=model_config.context_length,
            num_layers=model_config.num_layers,
            hidden_dim=model_config.hidden_dim,
            inner_dim=model_config.inner_dim,
            num_heads=model_config.num_heads,
            theta=model_config.theta,
            device=torch.device(model_config.device),
            dtype=getattr(torch, model_config.dtype),
        )
         
