"""Triton vector addition kernel (GPU only)."""

# import torch
# import triton
# import triton.language as tl
#
# from utils import register_impl
#
#
# @triton.jit
# def _vector_add_kernel(
#     a_ptr, b_ptr, out_ptr,
#     n,
#     BLOCK_SIZE: tl.constexpr,
# ):
#     pid = tl.program_id(0)
#     offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
#     mask = offsets < n
#     a = tl.load(a_ptr + offsets, mask=mask)
#     b = tl.load(b_ptr + offsets, mask=mask)
#     tl.store(out_ptr + offsets, a + b, mask=mask)
#
#
# @register_impl("vector_add", "triton", framework="torch", device="gpu")
# def vector_add_triton(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
#     n = a.numel()
#     out = torch.empty_like(a)
#     BLOCK_SIZE = 1024
#     grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
#     _vector_add_kernel[grid](a, b, out, n, BLOCK_SIZE=BLOCK_SIZE)
#     return out
