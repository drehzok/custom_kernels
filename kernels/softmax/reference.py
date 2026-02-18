"""Reference vector addition using framework defaults."""

import jax
from jax.nn import softmax

from utils import register_impl


@register_impl("softmax", "reference", framework="jax")
def softmax_jax(a: jax.Array) -> jax.Array:
    return softmax(a,axis=-1)
