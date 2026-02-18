# custom_kernels
Implementation of custom kernels in Pallas/Triton/HIP

## Benchmark workflow

Each kernel package owns its benchmark settings in `kernels/<kernel_name>/config.py`
as `BENCHMARK_CONFIG`.

`BENCHMARK_CONFIG` fields:
- `input_fn` (required unless `input_fns` is set): callable receiving one item from `sizes`; returns either:
  - `args_tuple`
  - or `(args_tuple, kwargs_dict)`
- `input_fns` (optional): dict of framework-specific input builders, e.g.
  - `{"jax": make_input_jax, "torch": make_input_torch}`
  - use this when a kernel supports multiple frameworks with different tensor types
- `sizes` (required): list of benchmark size descriptors. A descriptor can be:
  - scalar (`int`) for 1D kernels
  - tuple/list (for multi-dimensional kernels)
  - dict (if you want named dimensions/params)
- `framework` (optional): `"jax"` or `"torch"`
- `device` (optional): `"cpu"`, `"gpu"`, or `"tpu"`
- `warmup` (optional, default `3`)
- `repeats` (optional, default `10`)
- `correctness` (optional, default `True`)
- `csv_path` (optional, default `benchmarks/<kernel_name>.csv`)

Run benchmarks with:

```bash
python -m utils.run_bench <kernel_name>
```

Framework override (when needed):

```bash
python -m utils.run_bench <kernel_name> --framework jax
python -m utils.run_bench <kernel_name> --framework torch
```

Examples:

```bash
python -m utils.run_bench vector_add
python -m utils.run_bench softmax
```

### Multi-dimensional input examples

Unary kernel (e.g. softmax over rows):

```python
# kernels/softmax/config.py
import jax
import jax.numpy as jnp

def make_input(size):
    m, n = size
    x = jax.random.normal(jax.random.PRNGKey(0), (m, n), dtype=jnp.float32)
    return (x,)

BENCHMARK_CONFIG = {
    "input_fn": make_input,
    "sizes": [(128, 128), (512, 512), (1024, 1024)],
    "framework": "jax",
}
```

Binary kernel (e.g. matmul):

```python
# kernels/matmul/config.py
import jax
import jax.numpy as jnp

def make_input(size):
    m, k, n = size
    a = jax.random.normal(jax.random.PRNGKey(0), (m, k), dtype=jnp.float32)
    b = jax.random.normal(jax.random.PRNGKey(1), (k, n), dtype=jnp.float32)
    return (a, b)

BENCHMARK_CONFIG = {
    "input_fn": make_input,
    "sizes": [(128, 128, 128), (256, 256, 256), (512, 512, 512)],
    "framework": "jax",
}
```

With kernel kwargs (example: axis):

```python
def make_input(size):
    m, n = size
    x = jax.random.normal(jax.random.PRNGKey(0), (m, n), dtype=jnp.float32)
    return (x,), {"axis": -1}
```

Framework-specific input builders:

```python
# kernels/vector_add/config.py
import jax
import jax.numpy as jnp

def make_input_jax(n):
    a = jax.random.normal(jax.random.PRNGKey(0), (n,), dtype=jnp.float32)
    b = jax.random.normal(jax.random.PRNGKey(1), (n,), dtype=jnp.float32)
    return (a, b)

def make_input_torch(n):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a = torch.randn(n, dtype=torch.float32, device=device)
    b = torch.randn(n, dtype=torch.float32, device=device)
    return (a, b)

BENCHMARK_CONFIG = {
    "input_fns": {
        "jax": make_input_jax,
        "torch": make_input_torch,
    },
    "sizes": [1024, 4096, 16384],
    "framework": "jax",
}
```
