#pragma once

#include <cstdint>

#if defined(__HIP__)
#include <hip/hip_runtime.h>
#include <hip/hip_cooperative_groups.h>

// Keep the runtime calls in the shared CUDA sources unchanged.
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaSuccess hipSuccess
#define cudaGetErrorString hipGetErrorString
#define cudaMemcpy hipMemcpy
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemset hipMemset
#define __trap() __builtin_trap()
#else
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cooperative_groups.h>
#define GLM_FORCE_CUDA
#endif

namespace cg = cooperative_groups;
