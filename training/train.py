"""Train the letter model on recorded clips. Run from the project root: python -m training.train

Reads training/data, saves training/model.pt."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from training.record import DATA, FRAMES, LABELS

MODEL = Path(__file__).with_name("model.pt")
EPOCHS = 100


def prepare(clip):
    """Raw (30, 21, 3) clip -> (30, 63) model input. Live prediction must use this too."""
    seen = np.flatnonzero(~np.isnan(clip).any(axis=(1, 2)))
    if len(seen) == 0:
        return np.zeros((len(clip), 63), dtype=np.float32)

    # Fill each missing frame from the last seen one; frames before the first use the first.
    last_seen = np.searchsorted(seen, np.arange(len(clip)), side="right") - 1
    clip = clip[seen[last_seen.clip(min=0)]]

    # Use only the first frame's wrist and size: doing it per frame would erase J and Z's motion.
    wrist = clip[0, 0]
    size = np.linalg.norm(clip[0, 9] - wrist) or 1.0
    return ((clip - wrist) / size).reshape(len(clip), 63).astype(np.float32)


def load_clips(data):
    """Return inputs, label numbers and the session each clip came from."""
    paths = [(path, i) for i, label in enumerate(LABELS) for path in sorted((data / label).glob("*.npy"))]
    if not paths:
        raise SystemExit(f"No clips in {data}. Record some with: python -m training.record")
    x = torch.from_numpy(np.stack([prepare(np.load(path)) for path, _ in paths]))
    y = torch.tensor([i for _, i in paths])
    return x, y, np.array([path.stem.split("_")[0] for path, _ in paths])


class SignModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(63, 64, batch_first=True)
        self.out = nn.Linear(64, len(LABELS))

    def forward(self, x):
        _, hidden = self.gru(x)
        return self.out(hidden[-1])


def fit(x, y):
    torch.manual_seed(0)
    model = SignModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(1, EPOCHS + 1):
        total = 0.0
        for batch in torch.randperm(len(x)).split(32):
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        if epoch % 10 == 0:
            print(f"epoch {epoch}: loss {total / len(x):.3f}")
    return model


@torch.no_grad()
def predict(model, x):
    return model(x).argmax(dim=1)


def main():
    x, y, sessions = load_clips(DATA)
    counts = Counter(LABELS[i] for i in y.tolist())
    print("Clips:", ", ".join(f"{label} {counts[label]}" for label in LABELS))

    # Test on a whole unseen session: clips from one session are too alike to be a fair test.
    newest = max(sessions)
    test = torch.from_numpy(sessions == newest)
    if test.all():
        print("WARNING: only one session, so there is nothing to test on. Record another one.")
        test = torch.zeros_like(test)

    model = fit(x[~test], y[~test])
    print(f"Training accuracy: {(predict(model, x[~test]) == y[~test]).float().mean():.0%}")
    if test.any():
        guesses, answers = predict(model, x[test]), y[test]
        print(f"Test accuracy: {(guesses == answers).float().mean():.0%} "
              f"({len(answers)} clips from session {newest})")
        mistakes = Counter((LABELS[a], LABELS[g]) for a, g in zip(answers.tolist(), guesses.tolist()) if a != g)
        for (answer, guess), n in mistakes.most_common(10):
            print(f"  {answer} mistaken for {guess}: {n}")
        untested = sorted(set(answers.tolist()) - set(y[~test].tolist()))
        if untested:
            print("Only in the newest session, so always wrong in this test:", ", ".join(LABELS[i] for i in untested))

        print("Training the final model on every session")
        model = fit(x, y)

    torch.save({"state_dict": model.state_dict(), "labels": LABELS, "frames": FRAMES}, MODEL)
    print(f"Saved {MODEL}")


if __name__ == "__main__":
    main()
