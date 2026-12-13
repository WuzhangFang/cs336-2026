import torch


class FlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        Q_TILE_SIZE = 16
        K_TILE_SIZE = 16
        batch, N_q, d = Q.shape
        # K.shape: (batch, Nk, d)
        N_k = K.shape[-2]
        # split into tiles
        T_q = (N_q + Q_TILE_SIZE - 1) // Q_TILE_SIZE
        T_k = (N_k + K_TILE_SIZE - 1) // K_TILE_SIZE
        for i in range(T_q):
            q_start, q_end = i * Q_TILE_SIZE, (i+1) * Q_TILE_SIZE
            Q_i = Q[:, q_start:q_end, :] # (batch, Bq, d)
            O_i = torch.zeros_like(Q_i)
            l_i = torch.zeros(Q_i.shape[:-1], device=Q.device, dtype=Q.dtype)
            m_i = torch.full(Q_i.shape[:-1], float("-inf"), device=Q.device, dtype=Q.dtype)
    

        


    @staticmethod
    def backward():
        raise NotImplementedError



