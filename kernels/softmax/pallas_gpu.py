"""Pallas vector addition kernel for GPU."""

# import jax
# import jax.numpy as jnp
# from jax.experimental import pallas as pl
#
# from utils import register_impl
#
#
# def _vector_add_kernel(a_ref, b_ref, o_ref):
#     o_ref[...] = a_ref[...] + b_ref[...]
#
#
# @register_impl("vector_add", "pallas_gpu", framework="jax", device="gpu")
# def vector_add_pallas_gpu(a: jax.Array, b: jax.Array) -> jax.Array:
#     n = a.shape[0]
#     block_size = 1024
#     grid = (n // block_size,)
#     return pl.pallas_call(
#         _vector_add_kernel,
#         out_shape=jax.ShapeDtypeStruct(a.shape, a.dtype),
#         grid=grid,
#         in_specs=[
#             pl.BlockSpec((block_size,), lambda i: (i,)),
#             pl.BlockSpec((block_size,), lambda i: (i,)),
#         ],
#         out_specs=pl.BlockSpec((block_size,), lambda i: (i,)),
#     )(a, b)
