# Differential Gaussian Rasterization

Used as the rasterization engine for the paper "3D Gaussian Splatting for Real-Time Rendering of Radiance Fields". If you can make use of it in your own research, please be so kind to cite us.

## Building with CUDA or ROCm

Initialize the pinned GLM dependency with `git submodule update --init third_party/glm`.
Install PyTorch for your GPU and the corresponding development toolkit. ROCm builds
need hipCC, hipCUB and rocPRIM. Both backends use the same Python API and
`torch.device("cuda")`.

### PyTorch extension

The installed PyTorch build selects the backend. Use one of these commands from
the repository root. Adjust `ROCM_HOME` to point to the full ROCm SDK.

```sh
# CUDA
python -m pip install --no-build-isolation .

# ROCm
ROCM_HOME=/opt/rocm python -m pip install --no-build-isolation .
```

For a local build and GPU tests, run the following instead. On ROCm, export
`ROCM_HOME` first. When cross-compiling, set `PYTORCH_ROCM_ARCH` (e.g. `gfx1100`)
or `TORCH_CUDA_ARCH_LIST` (e.g. `8.6`) for the target GPU.

```sh
python setup.py build_ext --inplace
python tests/test_rasterizer.py
```

The test script works with either an in-place build or an installed extension.
It checks complete images, radii and gradients against a double-precision CPU
reference, compares backward results with central differences, and exercises
depth sorting, alpha thresholds, and culling in a scene with 65,537 points.
Run `python tests/test_rasterizer.py -k finite_differences` for just the numerical
gradient check. Direct invocation exits with an error if no GPU is available.

### Full-resolution Waymo rasterizer benchmark

Use the same extension as the tests above, with NumPy and Pillow installed.
Pass trusted Waymo ZIPs under `--data-root` (default `~/Downloads/pilotd`)
with matching images, camera intrinsics and sparse LiDAR depth dictionaries.
The script streams frames directly from each archive at the original PNG dimensions.

```sh
python tests/benchmark_rasterizer.py --datasets 001 031 --variant both
python tests/benchmark_rasterizer.py --datasets 031 --frames 0 98 198 --cameras 0 1 2
python tests/benchmark_rasterizer.py --datasets 031 --concurrency 2 --platform rocm
```

Each view uses one fixed Gaussian per valid depth sample, with a pinhole camera,
a nominal two-pixel scale and color taken from the source pixel. The RGB and
degree-3 SH variants use the same colors. This measures rasterization with a
full-image L1 loss and gradients. It excludes optimizer updates, densification
and other Street Gaussians training stages.

By default, every frame and camera gets 10 warmup steps and 20 measured steps.
Adjust these with `--warmup` and `--iterations`. Each run in `build/performance/`
records the device and arguments, per-view JSONL timings and a CSV summary by
scene, variant and native resolution. GPU event times include visibility,
forward, loss and backward. Synchronized wall throughput excludes data loading,
transfer, warmup and checks. With two processes, throughput counts both workers
over their shared interval. Peak memory is PyTorch allocation per worker.

### Standalone CMake library

CUDA is the default. The HIP option requires CMake 3.21 or newer. Both builds
produce the `CudaRasterizer` target from the same `.cu` sources.

```sh
cmake -S . -B build/cuda
cmake --build build/cuda

# Example for Radeon RX 7900 XTX. Set the architecture for your GPU.
cmake -S . -B build/hip -DUSE_HIP=ON -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build build/hip
```

<section class="section" id="BibTeX">
  <div class="container is-max-desktop content">
    <h2 class="title">BibTeX</h2>
    <pre><code>@Article{kerbl3Dgaussians,
      author       = {Kerbl, Bernhard and Kopanas, Georgios and Leimk{\"u}hler, Thomas and Drettakis, George},
      title        = {3D Gaussian Splatting for Real-Time Radiance Field Rendering},
      journal      = {ACM Transactions on Graphics},
      number       = {4},
      volume       = {42},
      month        = {July},
      year         = {2023},
      url          = {https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/}
}</code></pre>
  </div>
</section>