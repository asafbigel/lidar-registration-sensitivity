"""Build upstream CPU-only neighbor/grid operators without requiring an nvcc toolkit."""

import os
import sys
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

repository = Path(sys.argv.pop(1)).resolve()
os.chdir(repository)
sources = [
    "extra/cloud/cloud.cpp",
    "cpu/grid_subsampling/grid_subsampling.cpp",
    "cpu/grid_subsampling/grid_subsampling_cpu.cpp",
    "cpu/radius_neighbors/radius_neighbors.cpp",
    "cpu/radius_neighbors/radius_neighbors_cpu.cpp",
    "pybind.cpp",
]
setup(
    name="geotransformer-cpu-operators",
    ext_modules=[
        CppExtension(
            "geotransformer.ext",
            sources=[str(repository / "geotransformer/extensions" / path) for path in sources],
            extra_compile_args=["-O2", "-g0"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
