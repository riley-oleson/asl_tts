"""Run with: python -m training.test_train"""
import tempfile
from pathlib import Path

import numpy as np

from training import train
from training.record import FRAMES, LABELS

rng = np.random.default_rng(0)
shape = rng.random((21, 3))


def fake_clip(moving):
    """Same handshape either way, so only the motion tells the two letters apart."""
    clip = np.tile(shape, (FRAMES, 1, 1)) + rng.normal(0, 0.01, (FRAMES, 21, 3)) + rng.random(3)
    if moving:
        clip += np.linspace(0, 1, FRAMES)[:, None, None]
    clip[[0, 10, 11]] = np.nan
    return clip.astype(np.float32)


still, moving = train.prepare(fake_clip(False)), train.prepare(fake_clip(True))
assert still.shape == (FRAMES, 63) and np.isfinite(still).all()
assert (moving[0, :3] == 0).all() and moving[-1, 0] > 0.5
assert (moving[10] == moving[9]).all() and (moving[11] == moving[9]).all()
empty = np.full((FRAMES, 21, 3), np.nan, dtype=np.float32)
assert (train.prepare(empty) == 0).all()

with tempfile.TemporaryDirectory() as tmp:
    data = Path(tmp)
    for label in ("i", "j", "nothing"):
        (data / label).mkdir()
        for session in ("20260101-000000", "20260102-000000"):
            for n in range(15):
                clip = empty if label == "nothing" else fake_clip(label == "j")
                np.save(data / label / f"{session}_{n:04}.npy", clip)

    x, y, sessions = train.load_clips(data)
    assert len(x) == 90 and set(y.tolist()) == {LABELS.index(s) for s in ("i", "j", "nothing")}
    first = sessions == "20260101-000000"
    model = train.fit(x[first], y[first])
    assert (train.predict(model, x[~first]) == y[~first]).float().mean() > 0.95

    # Whole script: the saved model must also know a letter recorded only in the newest session.
    (data / "a").mkdir()
    for n in range(15):
        clip = fake_clip(False)
        clip[:, 5:] *= 0.5  # a different handshape
        np.save(data / "a" / f"20260102-000000_{n:04}.npy", clip)
    train.DATA, train.MODEL = data, data / "model.pt"
    train.main()
    saved = train.torch.load(train.MODEL)
    assert saved["labels"] == LABELS
    model = train.SignModel()
    model.load_state_dict(saved["state_dict"])
    x, y, _ = train.load_clips(data)
    is_a = y == LABELS.index("a")
    assert is_a.sum() == 15 and (train.predict(model, x[is_a]) == y[is_a]).float().mean() > 0.9
print("ok")
