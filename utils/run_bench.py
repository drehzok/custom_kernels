"""Kernel benchmark runner using per-kernel config modules."""

import argparse
from importlib import import_module
from typing import Any, Callable

from utils.benchmark import benchmark_kernel


def load_benchmark_config(kernel_name: str) -> dict[str, Any]:
    module = import_module(f"kernels.{kernel_name}.config")
    config = getattr(module, "BENCHMARK_CONFIG", None)
    if not isinstance(config, dict):
        raise ValueError(f"kernels.{kernel_name}.config must define BENCHMARK_CONFIG dict")
    return config


def _resolve_framework(config: dict[str, Any], framework: str | None) -> str | None:
    if framework is not None:
        return framework
    return config.get("framework")


def _resolve_input_fn(config: dict[str, Any], framework: str | None) -> Callable:
    input_fns = config.get("input_fns")
    if input_fns is not None:
        if not isinstance(input_fns, dict):
            raise ValueError("BENCHMARK_CONFIG['input_fns'] must be a dict of framework->callable")
        if framework is None:
            raise ValueError("framework is required when using BENCHMARK_CONFIG['input_fns']")
        if framework not in input_fns:
            available = ", ".join(sorted(input_fns))
            raise ValueError(f"no input function for framework='{framework}'. available: {available}")
        return input_fns[framework]

    input_fn = config.get("input_fn")
    if not callable(input_fn):
        raise ValueError("BENCHMARK_CONFIG must define callable 'input_fn' or dict 'input_fns'")
    return input_fn


def run_kernel_benchmark(kernel_name: str, *, framework: str | None = None):
    config = load_benchmark_config(kernel_name)
    framework = _resolve_framework(config, framework)
    input_fn = _resolve_input_fn(config, framework)
    sizes = config["sizes"]

    benchmark_kernel(
        kernel_name,
        input_fn=input_fn,
        sizes=sizes,
        device=config.get("device"),
        framework=framework,
        warmup=config.get("warmup", 3),
        repeats=config.get("repeats", 10),
        correctness=config.get("correctness", True),
        csv_path=config.get("csv_path", f"benchmarks/{kernel_name}.csv"),
        auto_discover=True,
    )


def _parse_args():
    parser = argparse.ArgumentParser(description="Run benchmark for a kernel package")
    parser.add_argument("kernel_name", help="Kernel package name under kernels/")
    parser.add_argument(
        "--framework",
        choices=["jax", "torch"],
        default=None,
        help="Override framework from kernel config",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_kernel_benchmark(args.kernel_name, framework=args.framework)
