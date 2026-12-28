"""Deterministic row-wise sum on CUDA. The CPU path uses native PyTorch CSR."""

import ctypes
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import csr_matrix


@lru_cache(maxsize=1)
def _kernel():
    path = Path(__file__).with_name("aggregate.so")
    if not path.exists():
        raise FileNotFoundError("Build the CUDA kernel first (see README), or choose --device cpu")
    function = ctypes.CDLL(str(path)).sp
    function.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 6
    function.restype = ctypes.c_int
    return function


def _apply(matrix, x):
    ptr, col, val = matrix
    x = x.contiguous()
    if (
        x.ndim != 2
        or x.dtype != torch.float32
        or val.dtype != x.dtype
        or ptr.dtype != torch.int64
        or col.dtype != torch.int64
        or len(ptr) != len(x) + 1
        or any(v.device != x.device or not v.is_contiguous() for v in matrix)
    ):
        raise ValueError("Expected co-located float32 features and square CSR with int64 indices")
    y = torch.empty_like(x)
    with torch.cuda.device(x.device):
        status = _kernel()(
            *x.shape,
            *[a.data_ptr() for a in (ptr, col, val, x, y)],
            torch.cuda.current_stream().cuda_stream,
        )
    if status:
        raise RuntimeError(f"CUDA aggregation failed with status {status}")
    return y


def _transpose(matrix):
    source = csr_matrix(
        (
            matrix.values().cpu().numpy(),
            matrix.col_indices().cpu().numpy(),
            matrix.crow_indices().cpu().numpy(),
        ),
        shape=matrix.shape,
    ).T.tocsr()
    return tuple(
        torch.from_numpy(x).to(matrix.device)
        for x in (source.indptr.astype(np.int64), source.indices.astype(np.int64), source.data)
    )


class _Aggregate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix, x):
        if ctx.needs_input_grad[1]:
            # Only the uniform kernel has a differentiable input in the graph encoder.
            if not hasattr(matrix, "_districav_transpose"):
                matrix._districav_transpose = _transpose(matrix)
            ctx.transpose = matrix._districav_transpose
        return _apply((matrix.crow_indices(), matrix.col_indices(), matrix.values()), x)

    @staticmethod
    def backward(ctx, grad):
        return None, _apply(ctx.transpose, grad)


def aggregate(matrix, x):
    if not x.is_cuda:
        return matrix @ x
    if not torch.is_grad_enabled() or not x.requires_grad:
        return _apply((matrix.crow_indices(), matrix.col_indices(), matrix.values()), x)
    return _Aggregate.apply(matrix, x)
