import torch
from torch import nn
import numpy as np

EPOCHS = 6
BATCH = 48
MAX_SECONDS = 600


class SlackNet(nn.Module):
    def __init__(self, features, size=64):
        super().__init__()
        self.shrink = nn.Sequential(
            nn.Linear(features, size), nn.LayerNorm(size), nn.ReLU(), nn.Dropout(0.4)
        )
        self.nearby = nn.Conv1d(size, size, kernel_size=5, padding=2)
        self.gru = nn.GRU(size, size, batch_first=True, bidirectional=True)
        self.answer = nn.Sequential(nn.Dropout(0.4), nn.Linear(2 * size, 1))

    def forward(self, x):
        x = self.shrink(x)
        nearby = self.nearby(x.transpose(1, 2)).transpose(1, 2)
        x = x + torch.relu(nearby)
        x, _ = self.gru(x)
        return self.answer(x).squeeze(-1)


def make_batches(ids, tables, rng):
    ids = sorted(ids, key=lambda i: len(tables[i]) * rng.uniform(0.8, 1.25))
    batches = [ids[k : k + BATCH] for k in range(0, len(ids), BATCH)]
    rng.shuffle(batches)
    return batches

def pad(batch, tables, labels):
    longest = min(MAX_SECONDS, max(len(tables[i]) for i in batch))
    x = torch.zeros(len(batch), longest, tables[batch[0]].shape[1])
    y = torch.zeros(len(batch), longest)
    real = torch.zeros(len(batch), longest)
    for row, i in enumerate(batch):
        n = min(longest, len(tables[i]))
        x[row, :n] = tables[i][:n]
        y[row, :n] = labels[i][:n]
        real[row, :n] = 1
    return x, y, real

def scale(table, mean, std):
    return torch.from_numpy((table - mean) / std).float().clamp(-5, 5)

def train_network(tables, marked, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = np.concatenate(list(tables.values()))
    mean, std = rows.mean(axis=0), rows.std(axis=0) + 1e-6
    tables = {i: scale(table, mean, std) for i, table in tables.items()}
    labels = {i: torch.from_numpy(marked[i]).float() for i in tables}

    net = SlackNet(rows.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), weight_decay=0.05)
    steps = EPOCHS * int(np.ceil(len(tables) / BATCH))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 4e-3, total_steps=steps)
    loss_function = nn.BCEWithLogitsLoss(reduction="none")

    for _ in range(EPOCHS):
        for batch in make_batches(tables, tables, rng):
            x, y, real = pad(batch, tables, labels)
            loss = (loss_function(net(x), y) * real).sum() / real.sum()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1)
            optimizer.step()
            schedule.step()

    net.eval()
    return net, mean, std


def predict_network(trained, table):
    net, mean, std = trained
    with torch.inference_mode():
        return torch.sigmoid(net(scale(table, mean, std)[None]))[0].numpy()


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    tables = {i: rng.normal(size=(60, 3)).astype(np.float32) for i in range(960)}
    marked = {i: (table[:, 0] > 0).astype(np.float32) for i, table in tables.items()}
    trained = train_network(tables, marked, seed=0)
    guess = predict_network(trained, tables[0])
    assert guess.shape == (60,)
    assert ((guess > 0.5) == marked[0]).mean() > 0.9
    print("network.py works")