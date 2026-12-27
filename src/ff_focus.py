"""Where the lens focuses, read from the finished scene.

The depth of a subject changes on its way to the lens: the prior is corrected by a network,
shortened, steadied over time and kept in front of its backing. A focus taken from the prior
can miss the clicked part altogether, on the tail of a dog by half of the full blur. So the
focus is read from the very depth that is rendered, at the clicked part, which is followed
through the clip. Then the part is as sharp as on a flat subject, also where the depth is wrong.
"""

from collections import deque

import torch
from torch.nn import functional as F


def _at(image, points):
    """Bilinear lookup of c x h x w at n x 2 pixel centres, as n x c."""
    h, w = image.shape[-2:]
    grid = (points.to(image.dtype) + 0.5) * image.new_tensor([2 / w, 2 / h]) - 1
    return F.grid_sample(image[None], grid[None, None], align_corners=False, padding_mode="border")[0, :, 0].T


class Follow:
    """A clicked part of the subject, as a cloud of points moved from frame to frame by optical flow.

    Flow takes the tip of a wagging tail over to the scenery. A cloud that was lost moves on
    with the subject as a whole, and starts again on the subject if that is close by. If not,
    the part is hidden, and is looked for where it should be by now.
    """

    search = 54.0  # pixels

    def __init__(self, point, reach=9.0, stride=3):
        self.centre, self.reach, self.stride = torch.as_tensor(point, dtype=torch.float32), reach, stride
        self.points, self.last = None, None
        self.shift = 0.0
        self.sure, self.seen = 1.0, True  # share of the cloud that was found again, and whether its depth can be read

    def settle(self):
        """Go to the nearest pixel of the subject. False if none is close by."""
        y, x = torch.nonzero(self.last, as_tuple=True)
        if not len(x):
            return False
        on = torch.stack([x, y], 1).float()
        gap = (on - self.centre).norm(dim=1)
        if gap.min() > self.search:
            return False
        self.centre = on[gap.argmin()]
        return True

    def seed(self, alpha):
        side = torch.arange(-self.reach, self.reach + 0.5, self.stride, device=alpha.device)
        cloud = torch.stack(torch.meshgrid(side, side, indexing="xy"), -1).reshape(-1, 2)
        h, w = alpha.shape[-2:]
        self.centre = self.centre.to(alpha.device).clamp(min=0).minimum(alpha.new_tensor([w - 1.0, h - 1.0]))
        cloud = self.centre + cloud[cloud.norm(dim=1) <= self.reach]
        cloud = cloud[((cloud >= 0) & (cloud <= cloud.new_tensor([w - 1, h - 1]))).all(1)]
        on = _at(alpha, cloud)[:, 0] > 0.5
        self.points = cloud[on] if on.any() else cloud
        self.full = len(self.points)

    def step(self, alpha, flow=None):
        """alpha is 1 x h x w. flow holds the fields to the frame before and from there to here, h x w x 2."""
        before, self.last = self.last, alpha[0] > 0.5
        if self.points is None:
            self.centre = self.centre.to(alpha.device)
            self.settle()
            self.seed(alpha)
            return self.points
        back, ahead = (v.permute(2, 0, 1).float() for v in flow)
        moved = self.points + _at(ahead, self.points)
        cycle = (moved + _at(back, moved) - self.points).norm(dim=1)
        kept = (cycle < 1.5) & (_at(alpha, moved)[:, 0] > 0.5)
        self.sure = float(kept.sum()) / self.full
        centre = moved[kept].median(0).values if kept.any() else self.centre
        near = kept & ((moved - centre).norm(dim=1) < 3 * self.reach)
        if self.sure >= 0.3 and near.any():
            self.centre, self.points, self.seen = centre, moved[near], True
            return self.points
        self.sure = 0.0
        if before.any():
            self.shift = ahead[:, before].median(1).values
        self.centre = self.centre + self.shift
        self.seen = self.settle()
        self.seed(alpha)
        return self.points


class Focus:
    """Depth to focus on in every frame, in the gauge of the scene: subject 1 on average, scenery 0.

    A flat subject is sharp wherever the focus lies in it. With relief its mean depth is the
    flank of a dog that walks towards the camera, and the face is blurred. Without a point the
    near part is used, the depth above share of the subject. point is x and y in pixels of the
    first frame. While the part is hidden the focus stays. spread smooths over time, in frames.
    A reading after the part was lost may belong to another part, so it counts doubtful times a
    sure one, and the frame that was clicked counts click times. Otherwise five uncertain frames
    after the click on a wagging tail take the focus off the tail in the clicked frame itself.
    """

    def __init__(self, point=None, share=0.85, spread=2.0, click=4.0, doubtful=0.3):
        self.follow = None if point is None else Follow(point)
        self.share, self.spread, self.ahead = share, spread, round(3 * spread)
        self.click, self.doubtful = click, doubtful
        self.found, self.weight = [], []

    @torch.no_grad()
    def observe(self, scene, distance, flow=None):
        """Take the frames in order. distance to the silhouette is 1 x 1 x h x w, flow as in Follow.step."""
        depth, alpha = scene.d[0, :1].float(), scene.alpha[0].float()
        value, weight = None, 1.0
        if self.follow is not None:
            cloud = self.follow.step(alpha, flow)
            on = _at(alpha, cloud)[:, 0] > 0.5
            if on.any() and self.follow.seen:
                value = _at(depth, cloud[on])[:, 0].median()
            if value is None or not self.follow.sure:
                weight = self.doubtful
            elif not self.found:
                weight = self.click
        else:
            solid = depth[(alpha > 0.9) & (distance[0] > 4)]
            if len(solid) < 200:
                solid = depth[alpha > 0.5]
            if len(solid):
                order = solid.sort().values
                value = order[min(len(order) - 1, int(self.share * len(order)))]
        self.found.append(float(value) if value is not None else self.found[-1] if self.found else 1.0)
        self.weight.append(weight)

    def at(self, j):
        """Smoothed focus of frame j. Needs the ahead frames after it, or the end of the clip."""
        first = max(0, j - self.ahead)
        near, sure = (torch.tensor(v[first : j + self.ahead + 1], dtype=torch.float64) for v in (self.found, self.weight))
        t = torch.arange(first, first + len(near), dtype=torch.float64) - j
        weight = sure * torch.exp(-t.square() / (2 * self.spread**2))
        return float((weight * near).sum() / weight.sum())


def in_focus(scenes, focus, companion=lambda: None):
    """Hold finished scenes back until their smoothed focus is known. Yields index, scene, companion, focus.

    focus observes the scenes while they are made. companion is read at that moment too.
    """
    held = deque()
    for j, scene in scenes:
        held.append((j, scene, companion()))
        while held and len(focus.found) > held[0][0] + focus.ahead:
            yield *held[0], focus.at(held[0][0])
            held.popleft()
    while held:
        yield *held[0], focus.at(held[0][0])
        held.popleft()
