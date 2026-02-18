"""Benchmarking framework for kernel implementations.

Usage:
    from utils import benchmark_kernel

    # After importing modules that register implementations:
    benchmark_kernel(
        "softmax",
        input_fn=lambda size: jax.random.normal(jax.random.PRNGKey(0), (size, size)),
        sizes=[256, 512, 1024, 2048, 4096],
    )
"""

import csv
import importlib
import pkgutil
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from tabulate import tabulate

from utils.registry import get_impls, Implementation, Device, Framework
from utils.testing import check_correctness


def _warmup_and_time(
    fn: Callable,
    args: tuple,
    kwargs: dict,
    warmup: int = 3,
    repeats: int = 10,
) -> tuple[float, float]:
    """Run warmup iterations, then time the function.

    Returns:
        (median_ms, std_ms)
    """
    # warmup
    for _ in range(warmup):
        out = fn(*args, **kwargs)
        _sync(out)

    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        out = fn(*args, **kwargs)
        _sync(out)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms

    times = np.array(times)
    return float(np.median(times)), float(np.std(times))


def _sync(x):
    """Block until computation completes (handles jax async dispatch + torch cuda)."""
    if hasattr(x, "block_until_ready"):  # jax
        x.block_until_ready()
    elif hasattr(x, "is_cuda") and x.is_cuda:  # torch cuda
        import torch
        torch.cuda.synchronize()


def benchmark_kernel(
    kernel_name: str,
    input_fn: Callable[[Any], tuple[tuple, dict]],
    sizes: Sequence[Any],
    *,
    device: Device | None = None,
    framework: Framework | None = None,
    warmup: int = 3,
    repeats: int = 10,
    correctness: bool = True,
    csv_path: str | Path | None = None,
    auto_discover: bool = True,
):
    """Benchmark all registered implementations for a kernel.

    Args:
        kernel_name: Name of the kernel to benchmark.
        input_fn: Callable that takes a size and returns (args_tuple, kwargs_dict)
            for the kernel. Can also return just args_tuple (kwargs default to {}).
        sizes: List of sizes to benchmark.
        device: Filter implementations by device.
        framework: Filter implementations by framework.
        warmup: Number of warmup iterations.
        repeats: Number of timed iterations.
        correctness: Whether to check correctness against 'reference' impl.
        csv_path: If given, write results to this CSV file.
    """
    if auto_discover:
        discover_kernel_impls(kernel_name)

    impls = get_impls(kernel_name, device=device, framework=framework)
    if not impls:
        print(f"No implementations registered for '{kernel_name}'")
        return

    # Find reference implementation for correctness checking
    ref_impl = None
    if correctness:
        refs = [i for i in impls if i.impl_name == "reference"]
        if refs:
            ref_impl = refs[0]

    # Results table: rows are sizes, columns are implementations
    headers = ["size"] + [f"{i.impl_name}\n({i.backend})" for i in impls]
    rows = []
    csv_rows = []

    print(f"\n{'=' * 60}")
    print(f"Benchmarking: {kernel_name}")
    print(f"Implementations: {', '.join(i.impl_name for i in impls)}")
    print(f"Warmup: {warmup}, Repeats: {repeats}")
    print(f"{'=' * 60}\n")

    # Correctness check at first size
    if ref_impl is not None and correctness:
        print("Correctness check...")
        raw = input_fn(sizes[0])
        args, kwargs = _unpack_input(raw)
        ref_out = ref_impl(*args, **kwargs)

        for impl in impls:
            if impl.impl_name == "reference":
                continue
            test_out = impl(*args, **kwargs)
            passed, msg = check_correctness(ref_out, test_out, name=impl.impl_name)
            status = "OK" if passed else "FAIL"
            print(f"  [{status}] {msg}")
        print()

    # Benchmark each size
    for size in sizes:
        raw = input_fn(size)
        args, kwargs = _unpack_input(raw)

        row = [str(size)]
        for impl in impls:
            try:
                median_ms, std_ms = _warmup_and_time(
                    impl.fn, args, kwargs, warmup=warmup, repeats=repeats
                )
                row.append(f"{median_ms:.3f} +/- {std_ms:.3f}")
                csv_rows.append({
                    "kernel": kernel_name,
                    "impl": impl.impl_name,
                    "backend": impl.backend,
                    "size": size,
                    "median_ms": median_ms,
                    "std_ms": std_ms,
                })
            except Exception as e:
                row.append(f"ERR: {e}")
                csv_rows.append({
                    "kernel": kernel_name,
                    "impl": impl.impl_name,
                    "backend": impl.backend,
                    "size": size,
                    "median_ms": None,
                    "std_ms": None,
                })
        rows.append(row)

    print(tabulate(rows, headers=headers, tablefmt="simple", stralign="right"))
    print(f"\n(times in ms, median +/- std over {repeats} runs)\n")

    # CSV export
    if csv_path is not None:
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["kernel", "impl", "backend", "size", "median_ms", "std_ms"]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"CSV saved to {csv_path}")


def discover_kernel_impls(kernel_name: str, *, verbose: bool = False):
    """Import kernel modules under kernels/<kernel_name> to trigger registration."""
    package_name = f"kernels.{kernel_name}"
    try:
        package = importlib.import_module(package_name)
    except Exception as exc:
        if verbose:
            print(f"[discover] failed to import {package_name}: {exc}")
        return

    package_path = getattr(package, "__path__", None)
    if package_path is None:
        return

    skip_modules = {"bench", "config"}
    for module_info in pkgutil.iter_modules(package_path):
        module_name = module_info.name
        if module_name.startswith("_") or module_name in skip_modules:
            continue
        full_name = f"{package_name}.{module_name}"
        try:
            importlib.import_module(full_name)
        except Exception as exc:
            if verbose:
                print(f"[discover] skipping {full_name}: {exc}")


def _unpack_input(raw):
    """Normalize input_fn output to (args, kwargs)."""
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], dict):
        return raw
    if isinstance(raw, tuple):
        return raw, {}
    return (raw,), {}
