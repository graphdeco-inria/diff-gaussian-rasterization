#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os

from setuptools import setup
from torch.utils.cpp_extension import (
    BuildExtension, CppExtension, CUDAExtension, IS_HIP_EXTENSION, ROCM_HOME,
)

include_dirs = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "glm")]
extension = CUDAExtension
options = {}
if IS_HIP_EXTENSION:
    # CUDAExtension runs hipify in the source tree. BuildExtension already
    # selects hipcc for .cu files, so compile our shared sources directly.
    extension = CppExtension
    include_dirs.append(os.path.join(ROCM_HOME, "include"))
    options = {
        "library_dirs": [os.path.join(ROCM_HOME, "lib")],
        "libraries": ["amdhip64", "c10_hip", "torch_hip"],
    }

setup(
    name="diff_gaussian_rasterization",
    packages=["diff_gaussian_rasterization"],
    ext_modules=[
        extension(
            name="diff_gaussian_rasterization._C",
            sources=[
                "cuda_rasterizer/rasterizer_impl.cu",
                "cuda_rasterizer/forward.cu",
                "cuda_rasterizer/backward.cu",
                "rasterize_points.cu",
                "ext.cpp",
            ],
            include_dirs=include_dirs,
            **options,
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
