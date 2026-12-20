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
            q_start, q_end = i * Q_TILE_SIZE, (i + 1) * Q_TILE_SIZE
            Q_i = Q[:, q_start:q_end, :]  # (batch, Bq, d)
            O_i = torch.zeros_like(Q_i)  # (batch, Bq, d)
            l_i = torch.zeros(Q_i.shape[:-1], device=Q.device, dtype=Q.dtype)  # (batch, Bq)
            m_i = torch.full(Q_i.shape[:-1], float("-inf"), device=Q.device, dtype=Q.dtype)  # (batch, Bq)
            for j in range(T_k):
                k_start, k_end = j * K_TILE_SIZE, (j + 1) * K_TILE_SIZE
                K_j = K[:, k_start:k_end, :]  # (batch, Bk, d)
                V_j = V[:, k_start:k_end, :]  # (batch, Bk, d)
                # pre-softmax attention score
                S_i = einsum(Q_i, K_j, "... Bq d, ... Bk d -> ... Bq Bk") / d**0.5  # (batch, Bq, Bk)
                # take the maximum between previous m_i and rowmax of S_i
                m_i_new = torch.maximum(m_i, S_i.max(dim=-1).values)  # (batch, Bq)
                alpha = torch.exp(m_i - m_i_new)  # (batch, Bq)
                P_i = torch.exp(S_i - m_i_new[..., None])  # (batch, Bq, Bk)
                l_i = alpha * l_i + P_i.sum(dim=-1)  # (batch, Bq)
                O_i = alpha[..., None] * O_i + einsum(P_i, V_j, "... Bq Bk, ... Bk d -> ... Bq d")  # (batch, Bq, d)
                m_i = m_i_new
            O_i = O_i / l_i[..., None]
            L_i = m_i + torch.log(l_i)
            O[:, q_start:q_end, :] = O_i
            L[:, q_start:q_end] = L_i
        ctx.save_for_backward(L, Q, K, V, O)
        ctx.causal = is_causal
        return O

    @staticmethod
    def backward(ctx, dO):
        L, Q, K, V, O = ctx.saved_tensors
        dQ, dK, dV = flash_backward(L, Q, K, V, O, dO, ctx.causal)
        return dQ, dK, dV, None


@torch.compile
def flash_backward(L, Q, K, V, O, dO, is_causal):
    batch, Nq, d = Q.shape
    Nk = K.shape[-2]
    D = (O * dO).sum(dim=-1)  # (batch, Nq)
    S = einsum(Q, K, "... Nq d, ... Nk d -> ... Nq Nk") / d**0.5  # (batch, Nq, Nk)
    if is_causal:
        q_idx = torch.arange(Nq, device=Q.device)
        k_idx = torch.arange(Nk, device=Q.device)
        mask = q_idx[..., None] >= k_idx[None, ...]
        S = torch.where(mask, S, -1e6)
    P = torch.exp(S - L[..., None])  # (batch, Nq, Nk)
    dV = einsum(P, dO, "... Nq Nk, ... Nq d -> ... Nk d")  # (batch, Nk, d)
    dP = einsum(dO, V, "... Nq d, ... Nk d -> ... Nq Nk")  # (batch, Nq, Nk)
    dS = P * (dP - D[..., None])  # (batch, Nq, Nk)
    dQ = einsum(dS, K, "... Nq Nk, ... Nk d -> ... Nq d") / d**0.5  # (batch, Nq, d)
    dK = einsum(dS, Q, "... Nq Nk, ... Nq d -> ... Nk d") / d**0.5  # (batch, Nk, d)
    return dQ, dK, dV


class FlashAttentionTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        Q_TILE_SIZE = 16
        K_TILE_SIZE = 16
        batch, N_q, d = Q.shape
        O = torch.empty_like(Q)
        L = torch.empty((batch, N_q), device=Q.device, dtype=Q.dtype)
        # K.shape: (batch, Nk, d)
        N_k = K.shape[-2]
        # query, batch
        grid = (triton.cdiv(N_q, Q_TILE_SIZE), batch)
        flash_fwd_kernel[grid](
            Q,
            K,
            V,
            O,
            L,
            Q.stride(0),
            Q.stride(1),
            Q.stride(2),
            K.stride(0),
            K.stride(1),
            K.stride(2),
            V.stride(0),
            V.stride(1),
            V.stride(2),
            O.stride(0),
            O.stride(1),
            O.stride(2),
            L.stride(0),
            L.stride(1),
            N_q,
            N_k,
            1 / d**0.5,
            D=d,
            Q_TILE_SIZE=Q_TILE_SIZE,
            K_TILE_SIZE=K_TILE_SIZE,
            is_causal=is_causal,
        )

        ctx.save_for_backward(L, Q, K, V, O)
        ctx.causal = is_causal
        return O

    @staticmethod
    def backward(ctx, dO):
        L, Q, K, V, O = ctx.saved_tensors
        dQ, dK, dV = flash_backward(L, Q, K, V, O, dO, ctx.causal)
        return dQ, dK, dV, None


@triton.jit
def flash_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    L_ptr,
    stride_qb,
    stride_qq,
    stride_qd,
    stride_kb,
    stride_kk,
    stride_kd,
    stride_vb,
    stride_vk,
    stride_vd,
    stride_ob,
    stride_oq,
    stride_od,
    stride_lb,
    stride_lq,
    N_QUERIES,
    N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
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
    # initialize a buffer to write to
    O_i = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    l_i = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    m_i = tl.full((Q_TILE_SIZE,), float("-inf"), dtype=tl.float32)
    Q_block = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")  # (Q_TILE_SIZE, D)
    # iterate key tiles
    for j in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
        K_block = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")  # (K_TILE_SIZE, D)
        V_block = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")  # (K_TILE_SIZE, D)
        # pre-softmax attention score
        S_i = tl.dot(Q_block, tl.trans(K_block)) * scale  # (Q_TILE_SIZE, K_TILE_SIZE)
        # causal mask
        if is_causal:
            q_idx = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
            k_idx = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
            mask = q_idx[:, None] >= k_idx[None, :]  # (Q_TILE_SIZE, K_TILE_SIZE)
            S_i = tl.where(mask, S_i, -1e6)
        # take the maximum between previous m_i and rowmax of S_i
        m_new = tl.maximum(m_i, tl.max(S_i, axis=1))  # (Q_TILE_SIZE,)
        alpha = tl.exp(m_i - m_new)  # (Q_TILE_SIZE,)
        P_i = tl.exp(S_i - m_new[:, None])  # (Q_TILE_SIZE, K_TILE_SIZE)
        l_i = alpha * l_i + tl.sum(P_i, axis=-1)  # (Q_TILE_SIZE,)
        O_i = alpha[:, None] * O_i + tl.dot(P_i.to(V_block.dtype), V_block)  # (Q_TILE_SIZE, D)
        m_i = m_new
        # move the pointer to next tile
        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))
    # normalize
    O_i = O_i / l_i[:, None]
    L_i = m_i + tl.log(l_i)
    # write to output pointer
    tl.store(O_block_ptr, O_i.to(O_block_ptr.type.element_ty), boundary_check=(0, 1))
    tl.store(L_block_ptr, L_i.to(L_block_ptr.type.element_ty), boundary_check=(0,))
