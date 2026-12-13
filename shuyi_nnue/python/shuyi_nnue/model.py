"""The student network, matching `include/shuyi_nnue/net.h`.

The parameters are stored so that `export.py` can write them out in the order the
C++ reader expects, and so that every name lines up with the binary layout:
codebook, cell policy vector, per-number policy, the three-layer value head.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .patterns import CELLS, CODEBOOK_SIZE

CHANNELS = 32
HIDDEN1 = 64
HIDDEN2 = 32
GLOBALS = 24
GROUPS = 9
FEATURE_SCALE = 32.0
POLICY_SCALE = 1024.0


def build_globals(boards: torch.Tensor, sides: torch.Tensor, plies: torch.Tensor,
                  posts: torch.Tensor) -> torch.Tensor:
    """The 24 global features, in the order of `buildGlobals` in net.h.

    `boards` is (N, 81) with +n red / -n black, `sides` is 0/1, `plies` the move
    number, `posts` a hand-count array (N, 2, 10) with index 0 unused.  `a2` is
    passed per sample through `a_values` separately by the trainer.
    """
    n = boards.shape[0]
    g = torch.zeros((n, GLOBALS), dtype=torch.float32, device=boards.device)
    red = posts[:, 0, 1:10].float() / 3.0
    black = posts[:, 1, 1:10].float() / 3.0
    g[:, 0:9] = red
    g[:, 9:18] = black
    g[:, 18] = torch.where(sides == 0, 1.0, -1.0)
    g[:, 19] = plies.float() / 54.0
    g[:, 20] = (boards == 0).sum(dim=1).float() / 81.0
    return g


def set_a_features(g: torch.Tensor, a_values: torch.Tensor) -> torch.Tensor:
    """Columns 21..23: P/30, A/10, |A|/10 (P computed by the caller)."""
    g[:, 22] = torch.clamp(a_values.float() / 10.0, -2.0, 2.0)
    g[:, 23] = torch.clamp(a_values.float().abs() / 10.0, 0.0, 2.0)
    return g


class ShuyiNnue(nn.Module):
    def __init__(self, channels: int = CHANNELS, hidden1: int = HIDDEN1,
                 hidden2: int = HIDDEN2, globals_dim: int = GLOBALS, groups: int = GROUPS):
        super().__init__()
        self.channels = channels
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.globals_dim = globals_dim
        self.groups = groups
        self.codebook = nn.Embedding(CODEBOOK_SIZE, channels)
        nn.init.normal_(self.codebook.weight, std=0.05)
        self.cell_w = nn.Parameter(torch.zeros(channels))
        self.cell_b = nn.Parameter(torch.zeros(1))
        self.num_w = nn.Parameter(torch.zeros(9, channels))
        self.num_b = nn.Parameter(torch.zeros(9))
        self.num_g = nn.Parameter(torch.zeros(9, globals_dim))
        value_inputs = 10 * channels + globals_dim
        self.v1 = nn.Linear(value_inputs, hidden1)
        self.v2 = nn.Linear(hidden1, hidden2)
        self.v3 = nn.Linear(hidden2, 1)
        self.v4 = nn.Linear(hidden2, 1)

    def pooled(self, indices: torch.Tensor) -> torch.Tensor:
        """(B, 81) long -> (B, 10C): mean over the board, then mean per 3x3 region."""
        e = self.codebook(indices)  # B, 81, C
        b = e.shape[0]
        c = e.shape[2]
        mean = e.mean(dim=1)
        groups = e.reshape(b, 3, 3, 3, 3, c).mean(dim=(2, 4)).reshape(b, self.groups, c)
        return torch.cat([mean, groups.reshape(b, self.groups * c)], dim=1)

    def forward(self, indices: torch.Tensor, globals_: torch.Tensor):
        e = self.codebook(indices)
        x = torch.cat([self.pooled(indices), globals_], dim=1)
        h = torch.relu(self.v1(x))
        h = torch.relu(self.v2(h))
        score = self.v3(h).squeeze(1)
        win = self.v4(h).squeeze(1)
        cell_logit = e @ self.cell_w + self.cell_b
        num_logit = torch.einsum("bck,nk->bcn", e, self.num_w)
        num_logit = num_logit + self.num_b.view(1, 1, 9) + (globals_ @ self.num_g.t()).unsqueeze(1)
        return {
            "score": score,
            "win": win,
            "cell": cell_logit,
            "num": num_logit,
        }
