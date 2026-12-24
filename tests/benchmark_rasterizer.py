#!/usr/bin/env python3
"""Benchmark the differentiable Gaussian rasterizer on full-resolution Waymo ZIPs.

Run from the repository with a matching CUDA or ROCm PyTorch build, the extension,
NumPy and Pillow. Use trusted archives with images/, lidar_depth/ and intrinsics/.
Default workload covers every frame and camera. Each step performs visibility,
rendering, full-image L1 loss and backward. Inputs stay fixed across repetitions.
Decode, upload, warmup, validation and logging are outside the timed interval.

    python tests/benchmark_rasterizer.py --datasets 001 031
    python tests/benchmark_rasterizer.py --datasets 031 --frames 0 98 198 --variant both
    python tests/benchmark_rasterizer.py --datasets 031 --cameras 0 1 2 --concurrency 2
"""

import argparse
import csv
import io
import json
import pickle
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path.home() / "Downloads" / "pilotd")
    parser.add_argument("--datasets", nargs="+", default=["001", "031"], help="Scene IDs under --data-root or absolute ZIP paths")
    parser.add_argument("--frames", type=int, nargs="+", help="Frame IDs, default all")
    parser.add_argument("--cameras", type=int, nargs="+", help="Camera IDs, default all")
    parser.add_argument("--variant", choices=["rgb", "sh", "both"], default="rgb",
                        help="Precomputed RGB, degree-3 spherical harmonics, or both")
    parser.add_argument("--warmup", type=int, default=10, help="Untimed steps per view")
    parser.add_argument("--iterations", type=int, default=20, help="Timed steps per view")
    parser.add_argument("--platform", choices=["cuda", "rocm"], help="Require this PyTorch backend")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--concurrency", type=int, choices=[1, 2], default=1,
                        help="Processes on the same GPU")
    parser.add_argument("--runs-dir", type=Path, default=Path("build/performance"))
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 0:
        parser.error("Need at least one iteration and nonnegative warmup")
    args.datasets = [(args.data_root / name).with_suffix(".zip").resolve() for name in args.datasets]
    for path in args.datasets:
        if not path.is_file():
            parser.error(f"Missing {path}. Select existing archives with --datasets or change --data-root.")
    if len({path.stem for path in args.datasets}) != len(args.datasets):
        parser.error("Use unique dataset names")
    backend = "rocm" if torch.version.hip else "cuda"
    if args.platform and args.platform != backend:
        parser.error(f"Requested {args.platform} but PyTorch is configured for {backend}")
    args.platform = backend
    if not 0 <= args.gpu_index < torch.cuda.device_count():
        parser.error(f"No {backend} GPU at index {args.gpu_index}")
    return args


class DepthReader(pickle.Unpickler):
    """Allow only the NumPy constructors used by the scalar depth dictionaries."""

    def find_class(self, module, name):
        if module == "numpy" and name in ("dtype", "ndarray"):
            return getattr(np, name)
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unexpected depth data type {module}.{name}")


def read_depth(data, shape):
    stream = io.BytesIO(data)
    fmt = np.lib.format
    version = fmt.read_magic(stream)
    if version not in ((1, 0), (2, 0)):
        raise ValueError(f"Unsupported depth NPY version {version}")
    header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
    dims, _, dtype = header(stream)
    if dims != () or dtype != np.dtype(object):
        raise ValueError("Expected a scalar depth dictionary")
    depth = DepthReader(stream).load().item()
    mask, z = depth["mask"], np.asarray(depth["value"], dtype=np.float32).reshape(-1)
    if mask.dtype != np.bool_ or mask.shape != shape or mask.sum() != z.size:
        raise ValueError("Depth mask or value count does not match the original image")
    v, u = np.nonzero(mask)
    valid = np.isfinite(z) & (z > 0.2)  # Match the rasterizer's near clipping plane.
    if not valid.any():
        raise ValueError("No usable LiDAR samples")
    return u[valid], v[valid], z[valid]


def views(archive, args):
    available = {}
    for name in archive.namelist():
        match = re.fullmatch(r"(.*/)?images/(\d+)_(\d+)\.png", name)
        if match:
            root, frame, camera = match.groups()
            key = int(frame), int(camera)
            if key in available:
                raise ValueError(f"Duplicate frame and camera {key} in {archive.filename}")
            available[key] = (root or "", f"{frame}_{camera}")
    if not available:
        raise ValueError(f"No images found in {archive.filename}")
    frames = sorted(set(args.frames or [f for f, _ in available]))
    cameras = sorted(set(args.cameras or [c for _, c in available]))
    selected = [(f, c) for f in frames for c in cameras]
    missing = set(selected) - available.keys()
    if missing:
        raise ValueError(f"Missing frame, camera {min(missing)} in {archive.filename}")
    return [(f, c, *available[f, c]) for f, c in selected]


def load_view(archive, root, stem, camera):
    with Image.open(io.BytesIO(archive.read(f"{root}images/{stem}.png"))) as image:
        rgb = np.array(image.convert("RGB"))
    h, w = rgb.shape[:2]
    u, v, z = read_depth(archive.read(f"{root}lidar_depth/{stem}.npy"), (h, w))
    intrinsics = np.loadtxt(io.BytesIO(archive.read(f"{root}intrinsics/{camera}.txt"))).ravel()
    fx, fy, cx, cy = map(float, intrinsics[:4])
    if not np.isfinite(intrinsics[:4]).all() or min(fx, fy) <= 0:
        raise ValueError("Invalid camera intrinsics")

    # One camera-space Gaussian per aligned depth. No lens warp or resampling.
    xyz = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z)).astype(np.float32)
    # Row-vector convention. ndc2Pix maps NDC -1 to pixel -0.5.
    projection = [[2 * fx / w, 0, 0, 0], [0, 2 * fy / h, 0, 0],
                  [(2 * cx + 1) / w - 1, (2 * cy + 1) / h - 1, 1, 1], [0, 0, 0, 0]]
    return rgb, rgb[v, u], xyz, projection, w / (2 * fx), h / (2 * fy)


def prepare(view, variant):
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    rgb, samples, xyz, projection, tanx, tany = view
    h, w = rgb.shape[:2]
    settings = GaussianRasterizationSettings(
        image_height=h, image_width=w, tanfovx=tanx, tanfovy=tany,
        bg=torch.zeros(3, device="cuda"), scale_modifier=1.0, viewmatrix=torch.eye(4, device="cuda"),
        projmatrix=torch.tensor(projection, device="cuda"), sh_degree=3 if variant == "sh" else 0,
        campos=torch.zeros(3, device="cuda"), prefiltered=False, debug=False,
    )
    target = torch.from_numpy(rgb).to("cuda").permute(2, 0, 1).contiguous().float().div_(255)
    points = torch.from_numpy(xyz).to("cuda")
    colors = torch.from_numpy(samples).to("cuda").float().div_(255)
    rotations = points.new_zeros((len(xyz), 4))
    rotations[:, 0] = 1
    # A nominal two-pixel standard deviation at each point's depth.
    fx = w / (2 * tanx)
    scales = (points[:, 2:] * (2 / fx)).repeat(1, 3)
    params = dict(means3D=points, means2D=torch.zeros_like(points), scales=scales,
                  rotations=rotations, opacities=points.new_full((len(xyz), 1), 0.8))
    if variant == "sh":
        sh = points.new_zeros((len(xyz), 16, 3))
        sh[:, 0] = (colors - 0.5) / 0.28209479177387814
        params["shs"] = sh
    else:
        params["colors_precomp"] = colors
    for tensor in params.values():
        tensor.requires_grad_()
    return GaussianRasterizer(settings), target, params


STAGES = ("visibility_ms", "forward_ms", "loss_ms", "backward_ms")


def measure(view, variant, warmup, events, barrier):
    rasterizer, target, params = prepare(view, variant)
    tensors = tuple(params.values())

    def step(marks):
        marks[0].record()
        visible = rasterizer.markVisible(params["means3D"])
        marks[1].record()
        # The Street Gaussians fork also returns depth and auxiliary maps.
        image, radii = rasterizer(**params)[:2]
        marks[2].record()
        loss = torch.nn.functional.l1_loss(image, target)
        marks[3].record()
        grads = torch.autograd.grad(loss, tensors)
        marks[4].record()
        return visible, radii, loss, grads, image.shape

    for _ in range(warmup):
        step(events[0])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    if barrier:
        barrier.wait()
    start = time.perf_counter_ns()
    for marks in events[:-1]:
        step(marks)
    visible, radii, loss, grads, shape = step(events[-1])
    torch.cuda.synchronize()
    end = time.perf_counter_ns()
    peak = torch.cuda.max_memory_allocated()
    if shape != (3, *view[0].shape[:2]):
        raise RuntimeError("Incorrect rendered dimensions")
    if not torch.stack([torch.isfinite(t).all() for t in (loss, *grads)]).all().item():
        raise RuntimeError("Non-finite loss or gradient")
    active = (radii > 0).sum().item()
    if active != len(visible) or not visible.all().item():
        raise RuntimeError(f"Expected all aligned points in view, got {active}/{len(visible)} active")
    times = np.array([[a.elapsed_time(b) for a, b in zip(m, m[1:])] for m in events])
    if not np.isfinite(times).all() or (times < 0).any() or times.sum() <= 0:
        raise RuntimeError("Invalid GPU event timing")
    return dict(start_ns=start, end_ns=end, peak_allocated_mib=peak / 2**20,
                active=active, l1=loss.item(), step_ms=times.sum(axis=1).tolist(),
                **dict(zip(STAGES, times.mean(axis=0).tolist())))


def worker(rank, args, out, barrier):
    torch.set_num_threads(1)
    torch.cuda.set_device(args.gpu_index)
    root = Path(__file__).resolve().parents[1]
    if any((root / "diff_gaussian_rasterization").glob("_C.*")):
        sys.path.insert(0, str(root))
    import diff_gaussian_rasterization as extension

    if rank == 0:
        manifest = dict(args=vars(args), command=sys.argv, torch=torch.__version__,
                        runtime=torch.version.hip or torch.version.cuda, gpu=torch.cuda.get_device_name(),
                        extension=extension._C.__file__)
        (out / "manifest.json").write_text(json.dumps(manifest, default=str, indent=2) + "\n")
        print(f"{args.platform} | {manifest['gpu']} | {args.concurrency} worker(s) | {out}", flush=True)
    variants = ("rgb", "sh") if args.variant == "both" else (args.variant,)
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(5)] for _ in range(args.iterations)]
    # Events are lazily allocated. Prime them once before any timed region.
    for marks in events:
        for event in marks:
            event.record()
    with (out / f"timing-{rank}.jsonl").open("w", buffering=1) as log:
        for path in args.datasets:
            with ZipFile(path) as archive:
                selected = views(archive, args)
                for index, (frame, camera, prefix, stem) in enumerate(selected, 1):
                    view = load_view(archive, prefix, stem, camera)
                    height, width = view[0].shape[:2]
                    for variant in variants:
                        row = dict(dataset=path.stem, frame=frame, camera=camera, worker=rank,
                                   width=width, height=height, variant=variant, gaussians=len(view[2]))
                        row.update(measure(view, variant, args.warmup, events, barrier))
                        print(json.dumps(row, allow_nan=False), file=log)
                    if rank == 0 and (index == 1 or index % 100 == 0 or index == len(selected)):
                        print(f"{path.name} | {index}/{len(selected)} views", flush=True)


def summarize(args, out):
    # Match the workers' intervals for each view so overlapping time is counted once.
    groups = defaultdict(lambda: defaultdict(list))
    for worker_id in range(args.concurrency):
        with (out / f"timing-{worker_id}.jsonl").open() as log:
            for line in log:
                row = json.loads(line)
                key = row["dataset"], row["variant"], row["width"], row["height"]
                groups[key][row["frame"], row["camera"]].append(row)
    summaries = []
    for (scene, variant, w, h), by_view in sorted(groups.items()):
        if any(len(batch) != args.concurrency for batch in by_view.values()):
            raise RuntimeError("Incomplete timing data")
        rows = [r for batch in by_view.values() for r in batch]
        elapsed_ns = sum(max(r["end_ns"] for r in batch) - min(r["start_ns"] for r in batch)
                         for batch in by_view.values())
        times = np.concatenate([r["step_ms"] for r in rows])
        rate = len(times) * 1e9 / elapsed_ns
        stages = {name: float(np.mean([r[name] for r in rows])) for name in STAGES}
        summaries.append(dict(platform=args.platform, dataset=scene, variant=variant, width=w, height=h,
                              workers=args.concurrency, views=len(by_view), steps=len(times),
                              mean_gaussians=np.mean([r["gaussians"] for r in rows]),
                              **stages, mean_step_ms=times.mean(), p50_step_ms=np.median(times),
                              p95_step_ms=np.percentile(times, 95), wall_steps_per_s=rate,
                              peak_worker_mib=max(r["peak_allocated_mib"] for r in rows)))
        print(f"{scene} {variant} {w}x{h} | {len(by_view)} views | "
              f"forward {stages['forward_ms']:.3f} ms | backward {stages['backward_ms']:.3f} ms | "
              f"{rate:.1f} steps/s")
    with (out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)


def main():
    args = arguments()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = args.runs_dir / f"{args.platform}-{stamp}"
    out.mkdir(parents=True)
    start = time.perf_counter()
    success = False
    try:
        if args.concurrency == 1:
            worker(0, args, out, None)
        else:
            context = torch.multiprocessing.get_context("spawn")
            barrier = context.Barrier(args.concurrency, timeout=180)
            torch.multiprocessing.spawn(worker, (args, out, barrier), nprocs=args.concurrency)
        summarize(args, out)
        success = True
    finally:
        status = dict(success=success, total_seconds_including_io=time.perf_counter() - start)
        (out / "exit.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    main()
