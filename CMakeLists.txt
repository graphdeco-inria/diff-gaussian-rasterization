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

cmake_minimum_required(VERSION 3.20)

project(DiffRast LANGUAGES CXX)

option(USE_HIP "Build the rasterizer with ROCm/HIP instead of CUDA" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)

set(RASTERIZER_SOURCES
	cuda_rasterizer/backward.cu
	cuda_rasterizer/forward.cu
	cuda_rasterizer/rasterizer_impl.cu
)

if(USE_HIP)
	cmake_minimum_required(VERSION 3.21)
	enable_language(HIP)
	set(CMAKE_HIP_STANDARD 17)
	set_source_files_properties(${RASTERIZER_SOURCES} PROPERTIES LANGUAGE HIP)
else()
	if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
		set(CMAKE_CUDA_ARCHITECTURES "75;86")
		set(DIFFRAST_DEFAULT_CUDA_ARCHS ON)
	endif()
	enable_language(CUDA)
	set(CMAKE_CUDA_STANDARD 17)
	# Keep Volta in the default list on toolkits that can target it.
	if(DIFFRAST_DEFAULT_CUDA_ARCHS AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13)
		list(PREPEND CMAKE_CUDA_ARCHITECTURES 70)
	endif()
endif()

add_library(CudaRasterizer
	${RASTERIZER_SOURCES}
	cuda_rasterizer/backward.h
	cuda_rasterizer/forward.h
	cuda_rasterizer/auxiliary.h
	cuda_rasterizer/gpu_compat.h
	cuda_rasterizer/rasterizer_impl.h
	cuda_rasterizer/rasterizer.h
)

target_include_directories(CudaRasterizer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cuda_rasterizer)
target_include_directories(CudaRasterizer PRIVATE third_party/glm)
