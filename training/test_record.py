"""Run with: python -m training.test_record"""
from types import SimpleNamespace as NS

import numpy as np

from training.record import FRAMES, MAX_MISSING, hand_points, is_usable

hand = [NS(x=i, y=i + 1, z=i + 2) for i in range(21)]
points = hand_points(NS(hand_landmarks=[hand]))
assert points.shape == (21, 3) and points[4].tolist() == [4, 5, 6]
assert np.isnan(hand_points(NS(hand_landmarks=[]))).all()

clip = np.zeros((FRAMES, 21, 3))
clip[:MAX_MISSING] = np.nan
assert is_usable("a", clip)
clip[MAX_MISSING] = np.nan
assert not is_usable("a", clip)
assert is_usable("nothing", clip)
print("ok")
