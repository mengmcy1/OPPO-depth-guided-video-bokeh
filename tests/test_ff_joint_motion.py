import unittest

import torch

from src.ff_joint_motion import Path, close_frames, cross, disagreement, solve_path, turn
from src.ff_parallax import offset

H = W = 128
FOCAL = 170.0
CENTRE = (W - 1) / 2


class Joint(unittest.TestCase):
    """A box in front of a tilted wall, seen by a camera that turns and moves sideways."""

    def setUp(self):
        torch.manual_seed(0)
        y, x = torch.meshgrid(torch.arange(H).double(), torch.arange(W).double(), indexing="ij")
        self.uv = torch.stack([x, y], -1)
        inside = (x > 44) & (x < 84) & (y > 40) & (y < 88)
        self.distance = torch.minimum(torch.minimum(x - 44, 84 - x), torch.minimum(y - 40, 88 - y))
        self.d = torch.where(inside, 1 + 0.002 * (x - 64), 0.003 * (y - 64))
        self.offset = 0.5  # inverse depth is d + offset
        self.frames = [j for j in range(-6, 7) if j]

    def pose(self, j):
        return turn(torch.tensor([[0.002 * j, 0.004 * j, 0.001 * j]]).double())[0], torch.tensor([0.012 * j, 0.004 * j, 0.002 * j]).double()

    def move(self, j, points, d):
        r, t = self.pose(j)
        ray = torch.cat([(points - CENTRE) / FOCAL, torch.ones_like(points[..., :1])], -1)
        u = ray @ r.T + t * (d[..., None] + self.offset)
        return FOCAL * u[..., :2] / u[..., 2:] + CENTRE

    def solve(self, wrong=None, **more):
        flows = {j: self.move(j, self.uv, self.d) - self.uv for j in self.frames}
        if wrong is not None:
            for j in flows:
                flows[j] = torch.where(wrong[..., None], self.move(j, self.uv, torch.ones_like(self.d)) - self.uv, flows[j])
        weights = {j: torch.ones(H, W).double() for j in self.frames}
        return solve_path(self.d, flows, weights, self.distance, centre_frame=0, **more)

    def error(self, path, d):
        worst = 0.0
        for i, j in enumerate(path.frames):
            p = torch.cat([self.uv, torch.ones_like(self.uv[..., :1])], -1) @ path.plane[i].T + d * path.direction[i]
            worst = max(worst, float((p[..., :2] / p[..., 2:] - self.move(j, self.uv, torch.full((H, W), d).double())).norm(dim=-1).max()))
        return worst

    def test_the_path_moves_every_depth_correctly(self):
        path = self.solve()
        self.assertEqual(sorted(path.frames), self.frames)
        for d in (0.0, 0.5, 1.0):
            self.assertLess(self.error(path, d), 0.1)
        self.assertLess(path.residual, 0.02)

    def test_a_wrong_depth_scale_goes_into_the_path_and_not_into_the_gauge(self):
        near = self.d.clone()
        self.d = torch.where(self.distance > 0, 1.0, 0.0).double()  # what a coarse prior says
        flows = {j: self.move(j, self.uv, near) - self.uv for j in self.frames}
        path = solve_path(self.d, flows, {j: torch.ones(H, W).double() for j in self.frames}, self.distance, centre_frame=0)
        n = (self.distance[path.index] > 0)
        depth = self.d[path.index] + path.correction
        self.assertAlmostEqual(float(depth[n].mean()), 1.0, places=6)
        self.assertAlmostEqual(float(depth[~n].median()), 0.0, places=6)
        self.assertLess(self.error(path, 1.0), 0.5)

    def test_colours_correct_scenery_that_the_flow_dragged_along(self):
        k = torch.arange(1, 6).double()
        paint = lambda p, s: torch.stack([(torch.sin(p[..., :1] * (0.11 + 0.03 * i) + p[..., 1:] * (0.05 * k) + s + i) / k).sum(-1) for i in range(3)]) * 0.12 + 0.5
        near = lambda p: (p[..., 0] > 44) & (p[..., 0] < 84) & (p[..., 1] > 40) & (p[..., 1] < 88)
        front, back = torch.ones(H, W).double(), torch.zeros(H, W).double()
        self.d = torch.where(self.distance > 0, 1.0, 0.0).double()

        def picture(j):
            def source(d):  # invert the motion of one flat surface
                p = self.uv.clone()
                for _ in range(30):
                    p = p + self.uv - self.move(j, p, d)
                return p
            a, b = source(front), source(back)
            return torch.where(near(a), paint(a, 0.0), paint(b, 2.0))

        wrong = (self.distance < 0) & (self.uv[..., 0] > 20) & (self.uv[..., 0] < 108)  # most of the wall follows the box
        pictures = {j: picture(j).float() for j in self.frames}
        only_flow = self.solve(wrong)
        both = self.solve(wrong, picture=picture(0).float(), pictures=pictures)
        self.assertGreater(self.error(only_flow, 0.0), 1.0)
        self.assertLess(self.error(both, 0.0), 0.3 * self.error(only_flow, 0.0))
        self.assertEqual(len(both.rivals), 3)

    def test_one_surface_alone_is_refused(self):
        self.distance = torch.full((H, W), -50.0).double()
        self.assertIsNone(self.solve())

    def test_disagreement_is_the_relative_change_of_the_parallax(self):
        def path(size):
            return Path([1, 2], torch.eye(3).double().expand(2, 3, 3), torch.tensor([[2.0 * size, 0, 0], [4.0 * size, 0, 0]]).double(), None, 0.0, 1.0, None, None, 0.0)
        a = path(1.0)
        self.assertEqual(disagreement(a, [1, 2], lambda h, c: offset(h, c, (0, 0))), float("inf"))
        a.rivals = [path(1.1), path(0.7)]
        self.assertAlmostEqual(disagreement(a, [1, 2], lambda h, c: offset(h, c, (0, 0))), 0.3, places=6)

    def test_rotation(self):
        w = torch.tensor([[0.0, 0.0, torch.pi / 2]], dtype=torch.float64)
        torch.testing.assert_close(turn(w)[0] @ torch.tensor([1.0, 0, 0]).double(), torch.tensor([0.0, 1, 0]).double(), atol=1e-9, rtol=0)
        torch.testing.assert_close(cross(w)[0] @ torch.tensor([1.0, 0, 0]).double(), torch.linalg.cross(w[0], torch.tensor([1.0, 0, 0]).double()))



class Close(unittest.TestCase):
    def path(self, places):
        direction = torch.tensor([[-x, -y, 0.0] for x, y in places]).double()
        return Path(list(range(len(places))), torch.eye(3).double().expand(len(places), 3, 3), direction, None, 0.0, 1.0, None, None, 0.0)

    def test_frames_too_near_and_outside_the_lens_are_left_out(self):
        used = close_frames(self.path([(0.1, 0), (4, 0), (0, -2), (9, 0)]), (64, 64), 6.4)
        self.assertEqual([v[0] for v in used], [2, 1])
        self.assertAlmostEqual(float(used[1][2][0]), 4.0)

    def test_many_frames_are_thinned_over_the_whole_lens(self):
        used = close_frames(self.path([(1.5 + 0.1 * i, 0) for i in range(40)]), (64, 64), 6.4)
        self.assertEqual((len(used), used[0][0], used[-1][0]), (10, 0, 39))

if __name__ == "__main__":
    unittest.main()
