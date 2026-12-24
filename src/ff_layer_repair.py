"""Edge repairs applied to every predicted scene before any lens setting.

All of them keep the closed-aperture picture. They act on subject colour in the
backing, in-between depths at backing steps, and the gaps that open there.
"""

from .ff_backing_range import bounded_backing
from .ff_depth_edges import settle_backing
from .ff_gap_fill import fill_gaps


def repair_layers(scene, distance, radius, bank=None):
    """distance is the signed distance to the tracked mask, radius the blur in pixels per depth unit.

    bank holds the backgrounds retrieved from other frames, as given to the query.
    """
    scene = bounded_backing(scene, distance, bank, size=41, reach=8.0)
    return fill_gaps(settle_backing(scene, radius, window=3, rounds=1))
