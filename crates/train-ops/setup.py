"""Build the `breadgin_train_ops` pybind11 extension (torch cpp_extension).

Usage (from crates/train-ops/, needs torch + CUDA toolkit):
    CUDA_HOME=/home/chleba/cuda-toolchain/opt/cuda python setup.py build_ext --inplace

Env: BREADGIN_CUDA_ARCH (default sm_80; sm_120 on RTX 5090 hosts) selects the
arch-tagged static archive cuda/libbreadgin_<arch>.a built by `make -C cuda all`.
"""
import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

ARCH = os.environ.get("BREADGIN_CUDA_ARCH", "sm_80").replace("_", "")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CUDA_DIR = os.path.join(REPO, "cuda")

setup(
    name="breadgin_train_ops",
    ext_modules=[
        CppExtension(
            "breadgin_train_ops",
            sources=["src/lib.cpp"],
            extra_compile_args=["-O3", "-std=c++17"],
            extra_link_args=[
                os.path.join(CUDA_DIR, f"libbreadgin_{ARCH}.a"),
                "-lcudart",
                "-lcublas",
            ],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)