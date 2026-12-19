import torch
import triton
import triton.language as tl
from einops import einsum


class FlashAttentionPytorch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        Q_TILE_SIZE = 16
        K_TILE_SIZE = 16
        batch, N_q, d = Q.shape
        O = torch.empty_like(Q)
        L = torch.empty((batch, N_q), device=Q.device, dtype=Q.dtype)
        # K.shape: (batch, Nk, d)
        N_k = K.shape[-2]
        # split into tiles
        T_q = (N_q + Q_TILE_SIZE - 1) // Q_TILE_SIZE
        T_k = (N_k + K_TILE_SIZE - 1) // K_TILE_SIZE
        for i in range(T_q):
            q_start, q_end = i * Q_TILE_SIZE, (i+1) * Q_TILE_SIZE
            Q_i = Q[:, q_start:q_end, :] # (batch, Bq, d)
            O_i = torch.zeros_like(Q_i) # (batch, Bq, d)
            l_i = torch.zeros(Q_i.shape[:-1], device=Q.device, dtype=Q.dtype) # (batch, Bq)
            m_i = torch.full(Q_i.shape[:-1], float("-inf"), device=Q.device, dtype=Q.dtype) # (batch, Bq)
            for j in range(T_k):
                k_start, k_end = j * K_TILE_SIZE, (j+1) * K_TILE_SIZE
                K_j = K[:, k_start:k_end, :] # (batch, Bk, d)
                V_j = V[:, k_start:k_end, :] # (batch, Bk, d)
                # pre-softmax attention score
                S_i = einsum(Q_i, K_j, "... Bq d, ... Bk d -> ... Bq Bk") / d**0.5 # (batch, Bq, Bk)
                # take the maximum between previous m_i and rowmax of S_i
                m_i_new = torch.maximum(m_i, S_i.max(dim=-1).values) # (batch, Bq)
                alpha = torch.exp(m_i - m_i_new) # (batch, Bq)
                P_i = torch.exp(S_i - m_i_new[..., None]) # (batch, Bq, Bk)
                l_i = alpha * l_i + P_i.sum(dim=-1) # (batch, Bq)
                O_i = alpha[..., None] * O_i + einsum(P_i, V_j, "... Bq Bk, ... Bk d -> ... Bq d") # (batch, Bq, d)
                m_i = m_i_new
            O_i = O_i / l_i[..., None]
            L_i = m_i + torch.log(l_i)
            O[:, q_start:q_end, :] = O_i
            L[:, q_start:q_end] = L_i
        ctx.save_for_backward(L, Q, K, V, O)
        ctx.causal = is_causal
        return O

    @staticmethod
    def backward():
        raise NotImplementedError


@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
):
    # Program indices
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    # Offset each pointer with the corresponding batch index
    # multiplied with the batch stride for each tensor
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )
    # iterate key tiles
    for j in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
        pass

