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

from .patterns import (ARM_MULTISETS, CELLS, CELL_GROUP, CODEBOOK_SIZE, STATES,
                       arm_multiset_table)

CHANNELS = 32
HIDDEN1 = 64
HIDDEN2 = 32
GLOBALS = 24
GROUPS = 9
CONTEXT = 8
FEATURE_SCALE = 32.0
POLICY_SCALE = 1024.0
CONTEST = 18  # the number ledger: 2 sides x 9 numbers
HANDS = 18  # the first 18 globals: remaining copies per side and number


def set_a_features(g: torch.Tensor, a_values: torch.Tensor) -> torch.Tensor:
    """Columns 22..23: A/10 and |A|/10 (the caller fills P/30 in column 21)."""
    g[:, 22] = torch.clamp(a_values.float() / 10.0, -2.0, 2.0)
    g[:, 23] = torch.clamp(a_values.float().abs() / 10.0, 0.0, 2.0)
    return g


class CrossMapping(nn.Module):
    """The pattern codebook as a tiny shared-parameter network, not a table.

    Rapfi (arXiv:2503.13178 §3.3) trains the pattern features with a small
    convolution whose weights are shared across every occurrence and exports
    the finished network as the codebook; an embedding of 177k rows leaves the
    rare rows without a gradient and overfits the common ones.  Here the shared
    parameters are an embedding per slot state plus an MLP over (centre state,
    sum of arm states), permutation-invariant because the pattern index keeps
    the arms as a sorted multiset.  `table()` evaluates it on all 177,100
    patterns, which is exactly what the existing SHUYINUE v2 export stores.
    """

    def __init__(self, channels: int, state_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.channels = channels
        self.state_dim = state_dim
        self.register_buffer("arm_table", torch.from_numpy(arm_multiset_table()).long(),
                             persistent=False)
        self.arm_emb = nn.Embedding(STATES, state_dim)
        self.centre_emb = nn.Embedding(STATES, state_dim)
        self.h1 = nn.Linear(2 * state_dim, hidden)
        self.h2 = nn.Linear(hidden, channels)
        nn.init.normal_(self.arm_emb.weight, std=0.5)
        nn.init.normal_(self.centre_emb.weight, std=0.5)
        nn.init.normal_(self.h1.weight, std=0.5 / (2 * state_dim) ** 0.5)
        nn.init.zeros_(self.h1.bias)
        nn.init.normal_(self.h2.weight, std=0.15 / hidden ** 0.5)
        nn.init.zeros_(self.h2.bias)

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        indices = indices.long()
        centre = indices // ARM_MULTISETS
        arms = self.arm_table[indices % ARM_MULTISETS]
        h = torch.cat([self.arm_emb(arms).sum(dim=-2), self.centre_emb(centre)], dim=-1)
        return self.h2(torch.relu(self.h1(h)))

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return self.lookup(indices)

    def table(self) -> torch.Tensor:
        index = torch.arange(CODEBOOK_SIZE, device=self.arm_table.device)
        return self.lookup(index)


class SpatialBlock(nn.Module):
    """One depthwise-separable 3x3 block over the 9x9 grid of pattern features.

    Depthwise + pointwise is the cheapest spatial mixing that can be updated
    incrementally in the engine: a move changes at most five cells' pattern
    embeddings, so a 3x3 layer only has to recompute the 21 cells around them
    (and 25 for the next layer), each at C*9 + C*C multiply-adds.  A full 3x3
    convolution at the same width would be 3x more expensive per changed cell
    and still only sees one more ring.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.pointwise = nn.Conv2d(channels, channels, 1)
        nn.init.kaiming_normal_(self.depthwise.weight, nonlinearity="relu")
        nn.init.zeros_(self.depthwise.bias)
        # Start near the identity so a freshly initialised trunk does not have
        # to re-learn E before the heads see anything useful.
        nn.init.normal_(self.pointwise.weight, std=0.05 / channels ** 0.5)
        nn.init.zeros_(self.pointwise.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + torch.relu(self.pointwise(torch.relu(self.depthwise(h))))


class ShuyiNnue(nn.Module):
    def __init__(self, channels: int = CHANNELS, hidden1: int = HIDDEN1,
                 hidden2: int = HIDDEN2, globals_dim: int = GLOBALS, groups: int = GROUPS,
                 context: int = CONTEXT, attn: int = 0, cell_mlp: int = 0, cell_id: int = 0,
                 spatial: bool = False, codebook: str = "table",
                 codebook_state: int = 16, codebook_hidden: int = 64,
                 trunk_blocks: int = 0, trunk_film: str = "pre",
                 value_no_hands: bool = False, value_film: str = "shared",
                 value_pool: int = 0):
        super().__init__()
        self.channels = channels
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.globals_dim = globals_dim
        self.groups = groups
        self.context = context
        self.attn = attn
        self.cell_mlp = cell_mlp
        self.cell_id_dim = cell_id
        self.spatial = spatial
        self.codebook_mode = codebook
        self.codebook_state = codebook_state
        self.codebook_hidden = codebook_hidden
        self.trunk_blocks = trunk_blocks
        self.trunk_film = trunk_film if trunk_blocks else "none"
        self.value_no_hands = bool(value_no_hands)
        self.value_film = value_film
        self.value_pool = int(value_pool)
        if value_film not in ("shared", "none"):
            raise ValueError("value_film must be 'shared' or 'none'")
        if self.value_pool < 0:
            raise ValueError("value_pool must be non-negative")
        if not trunk_blocks and (value_film != "shared" or self.value_pool):
            raise ValueError("value_film/value_pool need a spatial trunk")
        if value_film != "shared" and trunk_film != "post":
            raise ValueError("value_film='none' needs a post-trunk film for the policy")
        if self.value_pool and trunk_film != "post":
            raise ValueError("value_pool needs a post-trunk film for the policy")
        if self.value_no_hands and (value_film != "shared" or self.value_pool):
            raise ValueError("value_no_hands is the legacy v6 path; new value options need full globals")
        if self.value_no_hands and self.trunk_film == "pre":
            raise ValueError("value_no_hands needs --trunk-film post or none")
        # A spatial trunk replaces the v4 row/column/ledger inputs: the whole
        # point is that the value head reads the layout through H[c] instead of
        # through extra pooled summaries.
        if trunk_blocks:
            spatial = False
            self.spatial = False
        # v4 feeds rows, columns and the number ledger after the pooled blocks.
        if trunk_blocks:
            # mean + 9 region means + max over the board + globals.  The max is
            # the cheap "is there a threat anywhere" statistic; mean/regions
            # alone cannot say that one cell is decisive.  With value_no_hands
            # the value path (film input and value head) drops the 18
            # remaining-copy counts, which encode self-play hand style and do
            # not transfer to V0 positions; the policy head keeps the true
            # hands because its number prior needs them.
            self.policy_inputs = 11 * channels + globals_dim
            self.value_inputs = (self.policy_inputs - (HANDS if self.value_no_hands else 0)
                                 + self.channels * self.value_pool)
        else:
            if self.value_no_hands:
                raise ValueError("value_no_hands needs a spatial trunk")
            self.value_inputs = (28 * channels + CONTEST + globals_dim if spatial
                                 else 10 * channels + globals_dim)
            self.policy_inputs = self.value_inputs
        if codebook == "mapping":
            self.codebook = CrossMapping(channels, codebook_state, codebook_hidden)
        else:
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
        self.mod_h = nn.Linear(self.policy_inputs, context)
        # Both factors of tanh(mod_h(ctx)) @ mod_w enter this product.  Zero
        # initialising both makes each gradient proportional to the other
        # factor, so neither can ever leave zero (the old checkpoints had a
        # completely dead modulation branch).  Start both small and nonzero.
        self.mod_w = nn.Parameter(torch.empty(context, channels))
        nn.init.normal_(self.mod_w, std=0.02)
        self.num_ctx = nn.Parameter(torch.zeros(9, self.policy_inputs))
        nn.init.normal_(self.mod_h.weight, std=0.02)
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
            self.k_ctx = nn.Linear(self.policy_inputs, attn)
            nn.init.normal_(self.q_cell, std=0.02)
            nn.init.normal_(self.q_num, std=0.02)
            nn.init.normal_(self.k_ctx.weight, std=0.02)
            nn.init.zeros_(self.k_ctx.bias)

        # Optional per-cell hidden layer: [pattern embedding, board context] -> one
        # score.  Every other position-dependent term is a *linear* functional of
        # E[c] (the modulation, the region projection, the attention query all
        # reduce to <E[c], v(position)>), so a shared 32-wide codebook can only
        # express 32 directions per position.  One hidden layer breaks that
        # linearity; it is too expensive for the inner nodes (81 x 376 x width
        # MACs) but the prototype here answers whether the limitation is real.
        if cell_mlp:
            self.cell_hidden = nn.Linear(channels + self.policy_inputs, cell_mlp)
            self.cell_out = nn.Linear(cell_mlp, 1)
            nn.init.normal_(self.cell_hidden.weight, std=0.02)
            nn.init.zeros_(self.cell_hidden.bias)
            nn.init.normal_(self.cell_out.weight, std=0.02)
            nn.init.zeros_(self.cell_out.bias)

        # Optional per-cell identity query: <P[c], key(ctx)>.  The pattern
        # embedding aliases every cell whose five-cell cross looks the same, which
        # in the opening is most of the board, so no readout of E[c] can prefer one
        # of those cells over another.  A table indexed by the cell id (81 x width)
        # breaks the alias for 81 x width parameters and 81 x width MACs a node.
        if cell_id:
            self.cell_id = nn.Parameter(torch.empty(CELLS, cell_id))
            self.cell_key = nn.Linear(self.policy_inputs, cell_id)
            nn.init.normal_(self.cell_id, std=0.05)
            nn.init.normal_(self.cell_key.weight, std=0.02)
            nn.init.zeros_(self.cell_key.bias)

        # Value head: pooled features plus the globals.
        value_inputs = self.value_inputs
        self.v1 = nn.Linear(value_inputs, hidden1)
        self.v2 = nn.Linear(hidden1, hidden2)
        self.v3 = nn.Linear(hidden2, 1)
        self.v4 = nn.Linear(hidden2, 1)

        # Optional spatial trunk: FiLM conditioning of the pattern grid by the
        # global summary, then `trunk_blocks` depthwise-separable 3x3 blocks.
        # The heads read H[c] (81 cells) instead of the raw pattern embedding,
        # so their per-cell scores finally carry a spatial context.
        if trunk_blocks:
            if self.trunk_film in ("pre", "post"):
                # The same film weights condition the policy and value feature
                # maps: the policy applies them to the full globals (hands
                # included), the value to a copy with the 18 hand columns
                # zeroed.  One weight matrix keeps the policy path exactly
                # equal to v5 when the models are projected.
                self.film = nn.Linear(self.policy_inputs, 2 * channels)
                nn.init.zeros_(self.film.weight)
                nn.init.zeros_(self.film.bias)
            self.trunk = nn.ModuleList(SpatialBlock(channels) for _ in range(trunk_blocks))
            # Optional value readout: each learned query scores all 81 cells
            # and defines a softmax-weighted average of their features.  Four
            # queries can bring four different places of the board to the
            # value MLP, unlike one global mean or per-channel max.
            if self.value_pool:
                self.value_pool_q = nn.Parameter(torch.empty(self.value_pool, channels))
                nn.init.normal_(self.value_pool_q, std=0.02)

    def config_dict(self) -> dict:
        return dict(channels=self.channels, hidden1=self.hidden1, hidden2=self.hidden2,
                    globals_dim=self.globals_dim, groups=self.groups,
                    context=self.context, attn=self.attn, cell_mlp=self.cell_mlp,
                    cell_id=self.cell_id_dim, spatial=self.spatial,
                    codebook=self.codebook_mode, codebook_state=self.codebook_state,
                    codebook_hidden=self.codebook_hidden, trunk_blocks=self.trunk_blocks,
                    trunk_film=self.trunk_film, value_no_hands=self.value_no_hands,
                    value_film=self.value_film, value_pool=self.value_pool)

    @classmethod
    def from_checkpoint(cls, path):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(**blob["config"])
        model.load_state_dict(blob["state"])
        model.eval()
        return model

    def regions(self, e: torch.Tensor) -> torch.Tensor:
        b = e.shape[0]
        c = e.shape[2]
        return e.reshape(b, 3, 3, 3, 3, c).mean(dim=(2, 4)).reshape(b, self.groups, c)

    def forward(self, indices: torch.Tensor, globals_: torch.Tensor,
                contest: torch.Tensor | None = None):
        e = self.codebook(indices)  # B, 81, C
        b = e.shape[0]
        c = self.channels
        if self.trunk_blocks:
            value_globals = globals_[:, HANDS:] if self.value_no_hands else globals_
            grid = e.reshape(b, 9, 9, c).permute(0, 3, 1, 2)
            if self.trunk_film == "pre":
                # Condition the pattern grid on the global summary, then mix space.
                base = torch.cat([e.mean(dim=1),
                                  self.regions(e).reshape(b, self.groups * c),
                                  e.max(dim=1).values, globals_], dim=1)
                scale, shift = self.film(base).chunk(2, dim=-1)
                h = grid * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
            else:
                h = grid
            for block in self.trunk:
                h = block(h)
            trunk_feat = h.permute(0, 2, 3, 1).reshape(b, CELLS, c)
            if self.trunk_film == "post":
                # Global gain/shift after the trunk: the convolutions stay purely
                # local, so in the engine only the cells near a move are
                # recomputed; the gain is applied where the heads read H and to
                # the cell/number weights, not to all 81 inputs.  The policy film
                # sees the true hands; the value film applies the same weights
                # with the 18 hand globals zeroed, so hand style cannot leak
                # into the value.
                base = torch.cat([e.mean(dim=1),
                                  self.regions(e).reshape(b, self.groups * c),
                                  e.max(dim=1).values, globals_], dim=1)
                scale, shift = self.film(base).chunk(2, dim=-1)
                feat_policy = trunk_feat * (1.0 + scale[:, None, :]) + shift[:, None, :]
                if self.value_no_hands:
                    value_base = torch.cat(
                        [e.mean(dim=1),
                         self.regions(e).reshape(b, self.groups * c),
                         e.max(dim=1).values,
                         torch.zeros_like(globals_[:, :HANDS]), value_globals], dim=1)
                    vscale, vshift = self.film(value_base).chunk(2, dim=-1)
                    feat_value = trunk_feat * (1.0 + vscale[:, None, :]) + vshift[:, None, :]
                elif self.value_film == "none":
                    # The value head still sees all 24 globals, but the hands
                    # and other global scalars may not rescale every cell's
                    # representation before the spatial readout.
                    feat_value = trunk_feat
                else:
                    feat_value = feat_policy
            else:
                feat_policy = trunk_feat
                feat_value = trunk_feat
            mean = feat_policy.mean(dim=1)
            regions = self.regions(feat_policy)  # B, 9, C
            peak = feat_policy.max(dim=1).values
            policy_ctx = torch.cat(
                [mean, regions.reshape(b, self.groups * c), peak, globals_], dim=1)
            if self.value_no_hands:
                vmean = feat_value.mean(dim=1)
                vregions = self.regions(feat_value)
                vpeak = feat_value.max(dim=1).values
                value_ctx = torch.cat(
                    [vmean, vregions.reshape(b, self.groups * c), vpeak, value_globals], dim=1)
            elif self.value_film == "none":
                vmean = feat_value.mean(dim=1)
                vregions = self.regions(feat_value)
                vpeak = feat_value.max(dim=1).values
                value_ctx = torch.cat(
                    [vmean, vregions.reshape(b, self.groups * c), vpeak, globals_], dim=1)
            else:
                value_ctx = policy_ctx
            if self.value_pool:
                # One learned query per pool: score the 81 cells, normalise
                # across the board, then take the weighted average feature.
                pool_scores = torch.einsum("bck,qk->bqc", feat_value, self.value_pool_q)
                pool_weights = torch.softmax(pool_scores, dim=-1)
                pooled = torch.einsum("bqc,bck->bqk", pool_weights, feat_value)
                value_ctx = torch.cat([value_ctx, pooled.reshape(b, self.value_pool * c)], dim=1)
            feat = feat_policy
        else:
            mean = e.mean(dim=1)
            regions = self.regions(e)  # B, 9, C
            pooled = [mean, regions.reshape(b, self.groups * c)]
            if self.spatial:
                if contest is None:
                    raise ValueError("a spatial model needs the number ledger")
                grid = e.reshape(b, 9, 9, c)
                rows = grid.mean(dim=2).reshape(b, 9 * c)
                cols = grid.mean(dim=1).reshape(b, 9 * c)
                pooled += [rows, cols, contest]
            value_ctx = torch.cat(pooled + [globals_], dim=1)
            policy_ctx = value_ctx
            feat = e

        h = torch.relu(self.v1(value_ctx))
        h = torch.relu(self.v2(h))
        score = self.v3(h).squeeze(1)
        win = self.v4(h).squeeze(1)

        # Cell logits: local pattern with a globally modulated weight, plus the
        # cell's region mean and its static bias.
        hctx = torch.tanh(self.mod_h(policy_ctx))  # B, context
        w_node = self.cell_w.unsqueeze(0) + hctx @ self.mod_w  # B, C
        cell = torch.einsum("bck,bk->bc", feat, w_node)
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
            key = self.k_ctx(policy_ctx)                            # B, A
            q = torch.einsum("bck,ak->bac", e, self.q_cell)         # B, A, 81
            cell = cell + torch.einsum("bac,ba->bc", q, key)

        if self.cell_mlp:
            ctx_b = policy_ctx.unsqueeze(1).expand(-1, CELLS, -1)
            hidden = torch.relu(self.cell_hidden(torch.cat([e, ctx_b], dim=2)))
            cell = cell + self.cell_out(hidden).squeeze(-1)

        if self.cell_id_dim:
            cell = cell + torch.einsum("cw,bw->bc", self.cell_id, self.cell_key(policy_ctx))

        # Number logits: the cell's own score lifts all of its numbers; the local
        # pattern contributes a per-number differential; the globals shift each
        # number's prior; the per-cell table is the position-specific part.
        num = torch.einsum("bck,nk->bcn", feat, self.num_w)
        num = num + self.num_b.view(1, 1, 9)
        num = num + self.num_pos.unsqueeze(0)
        num = num + (policy_ctx @ self.num_ctx.t()).unsqueeze(1)
        num = num + cell.unsqueeze(-1)

        if self.attn:
            num = num + torch.einsum("na,ba->bn", self.q_num, key).unsqueeze(1)
        return {"score": score, "win": win, "cell": cell, "num": num}
