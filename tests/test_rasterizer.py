"""Numerical regression tests for the CUDA and ROCm PyTorch extension."""

import math
from pathlib import Path
import sys
import unittest

import torch


HAS_GPU = torch.cuda.is_available()

if __name__ == "__main__":
    if not HAS_GPU:
        sys.exit("No CUDA or ROCm GPU available. No rasterizer tests ran.")
    # Prefer an in-place build when invoking this file directly.
    root = Path(__file__).resolve().parents[1]
    if any((root / "diff_gaussian_rasterization").glob("_C.*")):
        sys.path.insert(0, str(root))
    print(f"PyTorch {torch.__version__} on {torch.cuda.get_device_name()}", flush=True)

if HAS_GPU:
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer


def composite(alpha, colors, bg):
    """Blend depth-sorted layers on CPU. Each column of alpha is one pixel."""
    alpha = torch.where(alpha < 1 / 255, 0., alpha.clamp_max(0.99))
    remaining = (1 - alpha).cumprod(0)
    before = torch.cat([torch.ones_like(remaining[:1]), remaining[:-1]])
    # The sample that crosses the early termination threshold is excluded.
    weights = torch.where(remaining < 1e-4, 0., before * alpha)
    return colors.T @ weights + bg[:, None] * (1 - weights.sum(0))


def cpu_reference(settings, means3D, means2D, opacities, colors_precomp, cov3D_precomp):
    """Float64 pinhole projection for visible, low-opacity points, without tiling."""
    h, w = settings.image_height, settings.image_width
    size = means3D.new_tensor([w, h])
    tan = means3D.new_tensor([settings.tanfovx, settings.tanfovy])
    view = settings.viewmatrix.cpu().double()
    camera = means3D @ view[:3, :3] + view[3, :3]
    z = camera[:, 2:]
    # means2D carries the gradient of a screen-space offset in NDC units.
    ndc = camera[:, :2] / ((z + 1e-7) * tan) + means2D[:, :2]
    center = ((ndc + 1) * size - 1) / 2

    # Push each symmetric 3D covariance through the perspective Jacobian.
    cov = cov3D_precomp[:, [[0, 1, 2], [1, 3, 4], [2, 4, 5]]]
    focal = size / (2 * tan)
    jac = torch.cat([torch.diag_embed(focal / z),
                     (-focal * camera[:, :2] / z.square()).unsqueeze(2)], dim=2)
    jac = jac @ view[:3, :3].T
    cov2 = jac @ cov @ jac.transpose(1, 2) + 0.3 * torch.eye(2, dtype=cov.dtype)
    lo, hi = torch.linalg.eigvalsh(cov2.detach()).unbind(1)
    spread = ((hi - lo) / 2).clamp_min(math.sqrt(0.1))
    radii = (3 * ((lo + hi) / 2 + spread).sqrt()).ceil().int()

    # All alpha values outside three standard deviations fall below 1/255
    # in these scenes. Evaluate every pixel independently of GPU tile ranges.
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    pixels = torch.stack([x, y], -1).reshape(-1, 2)
    delta = pixels - center[:, None, :]
    distance = ((delta @ torch.linalg.inv(cov2)) * delta).sum(-1)
    alpha = opacities * torch.exp(-0.5 * distance)
    order = z[:, 0].argsort(stable=True)
    image = composite(alpha[order], colors_precomp[order], settings.bg.cpu().double())
    return image.reshape(3, h, w), radii


def check_close(actual, expected, name, atol=1e-5, rtol=2e-5):
    torch.testing.assert_close(
        actual.detach().cpu(), expected.detach().float(), atol=atol, rtol=rtol,
        msg=lambda detail: f"{name}\n{detail}",
    )


@unittest.skipUnless(HAS_GPU, "Requires a CUDA or ROCm GPU")
class RasterizerTest(unittest.TestCase):
    def setUp(self):
        # The center pixel lies on a tile boundary and the edge tiles are partial.
        self.bg = torch.tensor([0.1, 0.2, 0.3], device="cuda")
        self.cov = torch.tensor([[0.01, 0., 0., 0.01, 0., 0.01]], device="cuda")
        self.rasterizer = GaussianRasterizer(GaussianRasterizationSettings(
            image_height=33, image_width=33, tanfovx=1.0, tanfovy=1.0,
            bg=self.bg, scale_modifier=1.0, viewmatrix=torch.eye(4, device="cuda"),
            projmatrix=torch.eye(4, device="cuda"), sh_degree=0,
            campos=torch.zeros(3, device="cuda"), prefiltered=False, debug=True,
        ))

    def test_depth_order_and_gradients(self):
        # Supply the far point first, followed by a near point and a culled one.
        xyz = torch.tensor([[0., 0., 2.], [0., 0., 1.], [0., 0., -1.]], device="cuda")
        self.assertEqual(self.rasterizer.markVisible(xyz).tolist(), [True, True, False])
        rgb = torch.eye(3, device="cuda", requires_grad=True)
        alpha = torch.tensor([[0.25], [0.5], [0.75]], device="cuda", requires_grad=True)
        image, radii = self.rasterizer(
            xyz, torch.zeros_like(xyz), alpha,
            colors_precomp=rgb, cov3D_precomp=self.cov.repeat(3, 1),
        )
        self.assertEqual((radii > 0).tolist(), [True, True, False])
        # At the projected means the Gaussian factor is exactly one.
        far = alpha[0] * rgb[0] + (1 - alpha[0]) * self.bg
        expected = alpha[1] * rgb[1] + (1 - alpha[1]) * far
        center = image[:, 16, 16]
        torch.testing.assert_close(center, expected)
        torch.testing.assert_close(image[:, 0, 0], self.bg)
        grads = torch.autograd.grad(center.sum(), (rgb, alpha))
        reference = torch.autograd.grad(expected.sum(), (rgb, alpha))
        torch.testing.assert_close(grads, reference)

    def test_spherical_harmonics_and_covariance(self):
        xyz = torch.tensor([[0., 0., 1.]], device="cuda", requires_grad=True)
        xy = torch.zeros_like(xyz, requires_grad=True)
        sh = torch.tensor([[[0.2, 0.1, -0.1]]], device="cuda", requires_grad=True)
        scales = torch.tensor([[0.1, 0.2, 0.1]], device="cuda", requires_grad=True)
        # Rotate the anisotropic footprint 30 degrees about the viewing axis.
        angle = math.pi / 6
        rotation = torch.tensor(
            [[math.cos(angle / 2), 0., 0., math.sin(angle / 2)]],
            device="cuda", requires_grad=True,
        )
        alpha = torch.tensor([[0.5]], device="cuda")
        image, _ = self.rasterizer(xyz, xy, alpha, shs=sh, scales=scales, rotations=rotation)
        rgb = 0.5 + 0.28209479177387814 * sh[:, 0]
        # R diag(scales**2) R^T, packed by upper triangle.
        cov = torch.tensor([[0.0175, -0.03 * math.sqrt(3) / 4, 0., 0.0325, 0., 0.01]],
                           device="cuda")
        expected, _ = self.rasterizer(xyz, xy, alpha, colors_precomp=rgb, cov3D_precomp=cov)
        torch.testing.assert_close(image, expected)
        image[:, 17, 17].sum().backward()
        for param in (xyz, xy, sh, scales, rotation):
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().max().item(), 0)

    def test_perspective_image_radii_and_gradients(self):
        # Unequal focal lengths, camera roll, translation and perspective divide.
        view = torch.tensor([[0.8, 0.6, 0., 0.], [-0.6, 0.8, 0., 0.],
                             [0., 0., 1., 0.], [0.04, -0.07, 0.1, 1.]])
        proj = torch.diag(torch.tensor([1 / 0.8, 1 / 1.1, 1., 0.]))
        proj[2, 3] = 1.
        for h, w, seed in [(1, 1, 1), (15, 17, 2), (16, 16, 3), (35, 49, 4)]:
            with self.subTest(height=h, width=w, seed=seed):
                settings = self.rasterizer.raster_settings._replace(
                    image_height=h, image_width=w, tanfovx=0.8, tanfovy=1.1,
                    viewmatrix=view.cuda(), projmatrix=(view @ proj).cuda(),
                    debug=False,
                )
                rng = torch.Generator().manual_seed(seed)
                n = 13
                xyz = torch.rand(n, 3, generator=rng) - 0.5
                xyz[:, 2] += 1.6
                a = torch.randn(n, 3, 3, generator=rng) * 0.05
                cov = a @ a.transpose(1, 2) + 0.012 * torch.eye(3)
                row, col = torch.triu_indices(3, 3)
                inputs = dict(
                    means3D=xyz, means2D=torch.zeros_like(xyz),
                    opacities=0.10 + 0.10 * torch.rand(n, 1, generator=rng),
                    colors_precomp=torch.rand(n, 3, generator=rng),
                    cov3D_precomp=cov[:, row, col],
                )
                cpu = {k: v.double().requires_grad_() for k, v in inputs.items()}
                gpu = {k: v.cuda().requires_grad_() for k, v in inputs.items()}
                expected, expected_radii = cpu_reference(settings, **cpu)
                image, radii = GaussianRasterizer(settings)(**gpu)
                check_close(image, expected, "image")
                torch.testing.assert_close(radii.cpu(), expected_radii)

                # A nonuniform upstream gradient exposes pixel/channel permutations.
                upstream = torch.randn(3, h, w, generator=rng)
                expected.backward(upstream.double())
                image.backward(upstream.cuda())
                for name in inputs:
                    check_close(gpu[name].grad, cpu[name].grad, name, atol=2e-4, rtol=3e-4)

    def test_scan_sort_and_batch_boundaries(self):
        for n in (255, 256, 257, 777, 4097):
            with self.subTest(points=n):
                rng = torch.Generator().manual_seed(n)
                # Ties must keep input order. Spread contributors across every
                # batch so the last partial batch still affects the center pixel.
                depth = torch.randint(1, 65, (n,), generator=rng).float() / 32 + 1
                order = depth.argsort(stable=True)
                xyz = torch.zeros(n, 3)
                xyz[:, 2] = depth
                rgb = torch.rand(n, 3, generator=rng).double().requires_grad_()
                alpha = torch.zeros(n, 1, dtype=torch.double)
                stride = 8 if n == 4097 else 1
                alpha[order[::stride]] = 0.007
                alpha.requires_grad_()
                expected = composite(alpha[order], rgb[order], self.bg.cpu().double())
                colors = rgb.detach().float().cuda().requires_grad_()
                opacity = alpha.detach().float().cuda().requires_grad_()
                image, radii = self.rasterizer(
                    xyz.cuda(), torch.zeros_like(xyz, device="cuda"), opacity,
                    colors_precomp=colors, cov3D_precomp=self.cov.repeat(n, 1),
                )
                self.assertTrue((radii > 0).all())
                center = image[:, 16, 16]
                check_close(center, expected[:, 0], "center")
                expected.sum().backward()
                center.sum().backward()
                check_close(colors.grad, rgb.grad, "color gradient")
                check_close(opacity.grad, alpha.grad, "opacity gradient")

    def test_sparse_visibility_across_scan_blocks(self):
        # Large runs of zero tile counts must leave the prefix sum unchanged.
        # The last point is the sole entry of the last 256-thread block.
        n = 65537
        rng = torch.Generator().manual_seed(42)
        keep = torch.zeros(n, dtype=torch.bool)
        keep[torch.randperm(n - 1, generator=rng)[:1024]] = True
        keep[-1] = True
        xyz = torch.rand(n, 3, generator=rng)
        xyz[:, :2] = 2 * xyz[:, :2] - 1
        xyz[:, 2] += 1
        xyz[~keep, 2] = -1
        rgb = torch.rand(n, 3, generator=rng).cuda()
        xyz, keep = xyz.cuda(), keep.cuda()
        torch.testing.assert_close(self.rasterizer.markVisible(xyz), keep)
        settings = self.rasterizer.raster_settings._replace(
            image_height=97, image_width=129, debug=False,
        )
        render = GaussianRasterizer(settings)

        def draw(points, colors):
            opacity = torch.full((len(points), 1), 0.05, device="cuda", requires_grad=True)
            image, radii = render(
                points, torch.zeros_like(points), opacity, colors_precomp=colors,
                cov3D_precomp=self.cov.repeat(len(points), 1),
            )
            return image, radii, opacity

        full, radii, alpha = draw(xyz, rgb)
        compact, compact_radii, compact_alpha = draw(xyz[keep], rgb[keep])
        torch.testing.assert_close(radii > 0, keep)
        torch.testing.assert_close(radii[keep], compact_radii)
        torch.testing.assert_close(full, compact)
        # Keep both graphs alive and backpropagate in reverse render order.
        upstream = torch.randn(compact.shape, generator=rng).cuda()
        compact.backward(upstream)
        full.backward(upstream)
        expected = torch.zeros_like(alpha)
        expected[keep] = compact_alpha.grad
        torch.testing.assert_close(alpha.grad, expected, atol=3e-5, rtol=1e-4)

    def test_empty_culled_and_offscreen(self):
        for points, visible in [
            ([], []),
            ([[0., 0., -1.], [0., 0., 0.2]], [False, False]),
            ([[5., 0., 1.], [0., -5., 1.]], [True, True]),
        ]:
            with self.subTest(points=points):
                xyz = torch.tensor(points, device="cuda").reshape(-1, 3).requires_grad_()
                # markVisible only checks the near plane. Tile assignment clips x/y.
                self.assertEqual(self.rasterizer.markVisible(xyz).tolist(), visible)
                n = len(points)
                rgb = torch.ones_like(xyz, requires_grad=True)
                alpha = torch.full((n, 1), 0.5, device="cuda", requires_grad=True)
                image, radii = self.rasterizer(
                    xyz, torch.zeros_like(xyz), alpha,
                    colors_precomp=rgb, cov3D_precomp=self.cov.repeat(n, 1),
                )
                self.assertEqual(radii.tolist(), [0] * n)
                # The binding returns a zero image for zero input points.
                expected = self.bg[:, None, None].expand(3, 33, 33) if n else torch.zeros_like(image)
                torch.testing.assert_close(image, expected)
                image.sum().backward()
                for tensor in (xyz, rgb, alpha):
                    torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor))

    def test_alpha_cutoff_cap_and_early_termination(self):
        xyz = torch.zeros(5, 3, device="cuda")
        xyz[:, 2] = torch.arange(1, 6, device="cuda")
        alpha = torch.tensor([[0.003], [1.0], [0.9], [0.95], [0.25]], device="cuda")
        rgb = torch.arange(15, device="cuda").reshape(5, 3).float() / 15
        rgb.requires_grad_()
        image, _ = self.rasterizer(
            xyz, torch.zeros_like(xyz), alpha,
            colors_precomp=rgb, cov3D_precomp=self.cov.repeat(5, 1),
        )
        # First alpha is below 1/255, second caps at 0.99. The fourth would
        # leave 0.00005 transmittance, so it and the fifth must be skipped.
        weights = torch.tensor([0., 0.99, 0.009, 0., 0.], device="cuda")
        center = image[:, 16, 16]
        torch.testing.assert_close(center, weights @ rgb + 0.001 * self.bg)
        center.sum().backward()
        torch.testing.assert_close(rgb.grad, weights[:, None].expand_as(rgb))

    def test_sh_degrees_and_clamped_gradients(self):
        # On the positive z-axis only the m=0 harmonic of each band survives.
        xyz = torch.tensor([[0., 0., 1.]], device="cuda")
        alpha = torch.tensor([[0.5]], device="cuda")
        for degree in range(4):
            with self.subTest(degree=degree):
                settings = self.rasterizer.raster_settings._replace(sh_degree=degree)
                count = (degree + 1) ** 2
                sh = torch.linspace(-0.1, 0.2, 3 * count).reshape(1, count, 3)
                sh[0, 0, 0] = -4.0  # force just the red channel to clamp
                sh.requires_grad_()
                basis = torch.zeros(count)
                for band in range(degree + 1):
                    basis[band * (band + 1)] = math.sqrt((2 * band + 1) / (4 * math.pi))
                color = (0.5 + basis @ sh[0]).clamp_min(0.)
                expected = 0.5 * (color + self.bg.cpu())
                coeffs = sh.detach().cuda().requires_grad_()
                image, _ = GaussianRasterizer(settings)(
                    xyz, torch.zeros_like(xyz), alpha, shs=coeffs, cov3D_precomp=self.cov,
                )
                center = image[:, 16, 16]
                check_close(center, expected, "SH color")
                center.sum().backward()
                expected.sum().backward()
                check_close(coeffs.grad, sh.grad, "SH gradient")

    def test_finite_differences(self):
        # An oblique viewing direction exercises all 16 basis functions.
        settings = self.rasterizer.raster_settings._replace(
            sh_degree=3, debug=False, campos=torch.tensor([-0.22, 0.475, 0.57], device="cuda"),
        )
        render = GaussianRasterizer(settings)
        inputs = dict(
            means3D=torch.tensor([[0.11, -0.055, 1.35]]),
            opacities=torch.tensor([[0.65]]),
            scales=torch.tensor([[0.16, 0.11, 0.09]]),
            rotations=torch.nn.functional.normalize(torch.tensor([[0.92, 0.2, -0.1, 0.3]])),
            shs=torch.linspace(-0.15, 0.15, 48).reshape(1, 16, 3),
        )
        inputs = {k: v.cuda().requires_grad_() for k, v in inputs.items()}
        xy = torch.zeros_like(inputs["means3D"])
        weights = torch.tensor([0.7, -0.4, 0.8], dtype=torch.double)

        def loss(**params):
            # An off-center pixel inside the footprint avoids discontinuities
            # at tile edges, depth ties, and the minimum-alpha threshold.
            image, _ = render(means2D=xy, **params)
            return weights @ image[:, 16, 19].cpu().double()

        loss(**inputs).backward()
        # Perturb the raw quaternion components just as the extension receives
        # them. means2D is a gradient output only and is tested in cpu_reference().
        steps = dict(means3D=5e-4, opacities=0.005, scales=5e-4, rotations=0.001, shs=0.01)
        for name, step in steps.items():
            with self.subTest(parameter=name), torch.no_grad():
                param = inputs[name]
                numerical = torch.empty_like(param, device="cpu")
                for i in range(param.numel()):
                    delta = torch.zeros_like(param)
                    delta.view(-1)[i] = step
                    plus = loss(**{**inputs, name: param + delta})
                    minus = loss(**{**inputs, name: param - delta})
                    numerical.view(-1)[i] = (plus - minus) / (2 * step)
                check_close(param.grad, numerical, name, atol=1.5e-4, rtol=0.003)


if __name__ == "__main__":
    unittest.main(verbosity=2)
