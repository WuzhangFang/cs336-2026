import torch
import triton

from cs336_basics.model import scaled_dot_product_attention
from cs336_systems.flash_attention import FlashAttentionTriton

batch = 1
device = torch.device("cuda")

@torch.compile
def pytorch_attention(Q, K, V):
    seq_len = Q.shape[1]
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=Q.device))
    return scaled_dot_product_attention(Q, K, V, mask)

def flash_attention(Q, K, V):
    return FlashAttentionTriton.apply(Q, K, V, True)

for d_model in [16, 32, 64, 128]:
    for seq_len in [256, 1024, 4096, 8192]:
        shape = (batch, seq_len, d_model)
        Q = torch.randn(shape, device=device, requires_grad=True)
        K = torch.randn(shape, device=device, requires_grad=True)
        V = torch.randn(shape, device=device, requires_grad=True)
        
        for name, attn in [("pytorch", pytorch_attention), ("flash", flash_attention)]:
            fwd = triton.testing.do_bench(lambda: attn(Q, K, V))
            fwd_bwd = triton.testing.do_bench(lambda: attn(Q, K, V).sum().backward(), grad_to_none=[Q, K, V])
            print(f"{name}: d={d_model} seq_len={seq_len} | fwd={fwd:.3f} ms | fwd+bwd={fwd_bwd:.3f} ms")
