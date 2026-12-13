"""The student network, matching `include/shuyi_nnue/net.h`.

Architecture, and why it is shaped this way:

  * the trunk is a pattern codebook: E[c] is a 32-wide feature of the 5-cell
    cross around c.  It is translation invariant by construction, which is right
    for the *value* (the game's score is a sum over local crosses) and wrong for
    the *policy*: two empty cells with the same cross would get the same logit,
    while a search says one is worth 30% and the other 2%.

  So the policy head gets three levels of context on top of the local pattern:

  * a static per-cell bias (`cell_pos`, `num_pos`) -- "the centre is worth more
    than the corner" is a real, position-specific effect;
  * the cell's 3x3 region mean (`reg_w`), which is the cheapest way to say "this
    shape matters more where my stones already are";
  * a global modulation of the cell weights (`mod_h`, `mod_w`): the weight vector
    that scores a cell's pattern is shifted by a function of the whole board, so
    the same pattern can be valued differently at different stages.

  The value head stays pooled-only: it predicts one number, and the global mean
  plus nine region means plus the globals are enough for it.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .patterns import CELLS, CELL_GROUP, CODEBOOK_SIZE

CHANNELS = 32
HIDDEN1 = 64
HIDDEN2 = 32
GLOBALS = 24
GROUPS = 9
CONTEXT = 8
FEATURE_SCALE = 32.0
POLICY_SCALE = 1024.0


def set_a_features(g: torch.Tensor, a_values: torch.Tensor) -> torch.Tensor:
    """Columns 22..23: A/10 and |A|/10 (the caller fills P/30 in column 21)."""
    g[:, 22] = torch.clamp(a_values.float() / 10.0, -2.0, 2.0)
    g[:, 23] = torch.clamp(a_values.float().abs() / 10.0, 0.0, 2.0)
    return g


class ShuyiNnue(nn.Module):
    def __init__(self, channels: int = CHANNELS, hidden1: int = HIDDEN1,
                 hidden2: int = HIDDEN2, globals_dim: int = GLOBALS, groups: int = GROUPS,
                 context: int = CONTEXT, attn: int = 0):
        super().__init__()
        self.channels = channels
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.globals_dim = globals_dim
        self.groups = groups
        self.context = context
        self.attn = attn
        self.codebook = nn.Embedding(CODEBOOK_SIZE, channels)
        nn.init.normal_(self.codebook.weight, std=0.05)

        # Policy head.
        self.cell_w = nn.Parameter(torch.zeros(channels))
        self.cell_b = nn.Parameter(torch.zeros(1))
        self.cell_pos = nn.Parameter(torch.zeros(CELLS))
        self.num_w = nn.Parameter(torch.zeros(9, channels))
        self.num_b = nn.Parameter(torch.zeros(9))
        self.num_pos = nn.Parameter(torch.zeros(CELLS, 9))
        self.reg_w = nn.Parameter(torch.zeros(channels))
        self.mod_h = nn.Linear(10 * channels + globals_dim, context)
        self.mod_w = nn.Parameter(torch.zeros(context, channels) * 0.1)
        self.num_ctx = nn.Parameter(torch.zeros(9, 10 * channels + globals_dim))
        nn.init.zeros_(self.mod_h.weight)
        nn.init.zeros_(self.mod_h.bias)

        # Optional attention term: a per-cell query against the board key.  The
        # modulation above shifts one shared 32-wide weight vector by a `context`
        # wide vector, so the whole board can only steer the move scores inside a
        # low-rank subspace.  A query/key dot product gives every cell its own
        # `attn`-wide direction, which is the cheapest way to make the policy
        # depend on the position instead of on one static preference table.
        if attn:
            self.q_cell = nn.Parameter(torch.empty(attn, channels))
            self.q_num = nn.Parameter(torch.empty(9, attn))
            self.k_ctx = nn.Linear(10 * channels + globals_dim, attn)
            nn.init.normal_(self.q_cell, std=0.02)
            nn.init.normal_(self.q_num, std=0.02)
            nn.init.normal_(self.k_ctx.weight, std=0.02)
            nn.init.zeros_(self.k_ctx.bias)

        # Value head: pooled features plus the globals.
        value_inputs = 10 * channels + globals_dim
        self.v1 = nn.Linear(value_inputs, hidden1)
        self.v2 = nn.Linear(hidden1, hidden2)
        self.v3 = nn.Linear(hidden2, 1)
        self.v4 = nn.Linear(hidden2, 1)

    def regions(self, e: torch.Tensor) -> torch.Tensor:
        b = e.shape[0]
        c = e.shape[2]
        return e.reshape(b, 3, 3, 3, 3, c).mean(dim=(2, 4)).reshape(b, self.groups, c)

    def forward(self, indices: torch.Tensor, globals_: torch.Tensor):
        e = self.codebook(indices)  # B, 81, C
        b = e.shape[0]
        c = self.channels
        mean = e.mean(dim=1)
        regions = self.regions(e)  # B, 9, C
        pooled = torch.cat([mean, regions.reshape(b, self.groups * c)], dim=1)
        ctx = torch.cat([pooled, globals_], dim=1)

        h = torch.relu(self.v1(ctx))
        h = torch.relu(self.v2(h))
        score = self.v3(h).squeeze(1)
        win = self.v4(h).squeeze(1)

        # Cell logits: local pattern with a globally modulated weight, plus the
        # cell's region mean and its static bias.
        hctx = torch.tanh(self.mod_h(ctx))  # B, context
        w_node = self.cell_w.unsqueeze(0) + hctx @ self.mod_w  # B, C
        cell = torch.einsum("bck,bk->bc", e, w_node)
        cell = cell + self.cell_b + self.cell_pos.unsqueeze(0)
        reg_score = torch.einsum("bgk,k->bg", regions, self.reg_w)
        cell = cell + reg_score[:, CELL_GROUP]

        # Attention term: <query(cell), key(board)>.  The modulation above shifts
        # one shared 32-wide weight vector by a `context`-wide vector, so the whole
        # board can only steer the cell scores inside a low-rank subspace.  A
        # query/key dot product gives every cell its own `attn`-wide direction,
        # which is the cheapest way to make the policy depend on the position
        # instead of on one static preference table.  It is folded into `cell`, so
        # it lifts that cell's numbers too.
        key = None
        if self.attn:
            key = self.k_ctx(ctx)                                   # B, A
            q = torch.einsum("bck,ak->bac", e, self.q_cell)         # B, A, 81
            cell = cell + torch.einsum("bac,ba->bc", q, key)

        # Number logits: the cell's own score lifts all of its numbers; the local
        # pattern contributes a per-number differential; the globals shift each
        # number's prior; the per-cell table is the position-specific part.
        num = torch.einsum("bck,nk->bcn", e, self.num_w)
        num = num + self.num_b.view(1, 1, 9)
        num = num + self.num_pos.unsqueeze(0)
        num = num + (ctx @ self.num_ctx.t()).unsqueeze(1)
        num = num + cell.unsqueeze(-1)

        if self.attn:
            num = num + torch.einsum("na,ba->bn", self.q_num, key).unsqueeze(1)
        return {"score": score, "win": win, "cell": cell, "num": num}
