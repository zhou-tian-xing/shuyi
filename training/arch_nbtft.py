"""The v5 trunk: nested bottleneck convolutions interleaved with attention.

Decided 2026-12-02 (see docs/reports/ARCH_V5_SPEC.zh-CN.md).  Three things here
are consequences of measurement rather than taste:

  * The trunk is sized by *sequential layer count*, not by parameters or FLOPs.
    On the 3080 at self-play batches b6c96 (21 layers, 83M MAC) ran 54,977
    evaluations/s while a 7nbt+3tf trunk (87 layers, 495M MAC) ran 10,241:
    22% more MAC bought back 2.6% of throughput, one extra layer costs ~5%.
  * That is why the trunk carries no BatchNorm.  Twelve norm layers are 20% of
    the runtime at this depth, and pre-activation BN cannot be folded into a
    residual sum anyway.  Fixed-scale initialisation (KataGo's `-fson` and what
    the external 18.6M model uses) replaces it; the two heads keep one BN each.
  * The value outlet is the known funnel.  96 channels were squashed to one
    number per cell and averaged before the MLP (2,873 parameters, 0.28% of the
    model); the external model that beat us 6-0 has a 2880-wide outlet.  Three
    pools over 96 channels is the cheap version of that.

Nothing here is wired into training/train_resnet.py yet, and there is no .bin
writer: the binary layout has to be written in lockstep with the engine reader
(engine/src/nn.cpp), which is the next step.  This module exists so the shapes,
the parameter count and the layer count are exact and guarded by a test instead
of drifting across a design document.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PLANES = 37
GLOBALS = 24
CELLS = 81
POLICY = 729
DIGITS = 9

# 4 nbt + 2 attention at 256/128, interleaved.  The bench spelling "4nbt2tf"
# puts both attention blocks at the end, which is not this shape: attention
# should mix once local features exist and again just before the heads.
TRUNK = ("nbt", "tf", "nbt", "nbt", "tf", "nbt")
CHANNELS = 256
MID = 128
HEADS = 8
POLICY_CHANNELS = 32
VALUE_CHANNELS = 96
VALUE_HIDDEN = 96


class NbtBlock(nn.Module):
    """Bottleneck: 1x1 C->C/2, two 3x3 at C/2, 1x1 back to C, residual.

    The 3x3 convolutions run at half width.  That is what makes the block
    cheap: two 3x3 at 128 cost 0.17 of two 3x3 at 256 for the same receptive
    field.  Pre-activation, no normalisation (see the module docstring).
    """

    def __init__(self, channels, mid):
        super().__init__()
        self.down = nn.Conv2d(channels, mid, 1, bias=True)
        self.conv1 = nn.Conv2d(mid, mid, 3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(mid, mid, 3, padding=1, bias=True)
        self.up = nn.Conv2d(mid, channels, 1, bias=True)

    def forward(self, x):
        y = F.mish(self.down(F.mish(x)))
        y = F.mish(self.conv1(y))
        y = F.mish(self.conv2(y))
        return x + self.up(y)


def relative_bias_index(height, width):
    """Two [h*w*h*w] long tensors indexing a (2h-1)x(2w-1) relative table."""
    rows = torch.arange(height)
    cols = torch.arange(width)
    token_r = rows.repeat_interleave(width)
    token_c = cols.repeat(width)
    dr = token_r[:, None] - token_r[None, :] + (height - 1)
    dc = token_c[:, None] - token_c[None, :] + (width - 1)
    return dr.flatten(), dc.flatten()


class AttentionBlock(nn.Module):
    """Post-LN self attention over the 81 cells with a learned relative bias.

    Attention is cheap at this board size: 81 tokens is 6,561 pairs and the
    kernel is a batched 81x81x32 matmul.  The bias is a 17x17 table per head
    (2,312 parameters), not the external model's smolgen, which spends a
    384-dim MLP generating the same table dynamically.  If a static table turns
    out to be the limitation, smolgen replaces `self.bias` and nothing else.
    """

    def __init__(self, channels, heads=HEADS, ffn=2):
        super().__init__()
        assert channels % heads == 0
        self.heads = int(heads)
        self.unit = channels // self.heads
        self.ln1 = nn.LayerNorm(channels)
        self.q = nn.Linear(channels, channels)
        self.k = nn.Linear(channels, channels)
        self.v = nn.Linear(channels, channels)
        self.out = nn.Linear(channels, channels)
        self.ln2 = nn.LayerNorm(channels)
        self.ff1 = nn.Linear(channels, channels * ffn)
        self.ff2 = nn.Linear(channels * ffn, channels)
        self.bias = nn.Parameter(torch.zeros(self.heads, 17, 17))
        index_r, index_c = relative_bias_index(9, 9)
        self.register_buffer("index_r", index_r)
        self.register_buffer("index_c", index_c)

    def forward(self, x):
        b, c, h, w = x.shape
        n = h * w
        tokens = x.flatten(2).transpose(1, 2)                 # [B, 81, C]
        normed = self.ln1(tokens)
        q = self.q(normed).view(b, n, self.heads, self.unit).transpose(1, 2)
        k = self.k(normed).view(b, n, self.heads, self.unit).transpose(1, 2)
        v = self.v(normed).view(b, n, self.heads, self.unit).transpose(1, 2)
        bias = self.bias[:, self.index_r, self.index_c].view(self.heads, n, n)
        scores = q @ k.transpose(-2, -1) / self.unit ** 0.5 + bias.unsqueeze(0)
        attended = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(b, n, c)
        tokens = tokens + self.out(attended)
        tokens = tokens + self.ff2(F.mish(self.ff1(self.ln2(tokens))))
        return tokens.transpose(1, 2).reshape(b, c, h, w)


class PolicyHead(nn.Module):
    """Cell feature 256 -> 32 -> 9, plus a pooled 32-vector from the globals.

    `conv1x1(concat(cell, pooled))` is exactly `conv1x1(cell) + conv1x1(pooled)`,
    so the head is two 1x1 convolutions: the engine already owns "different
    in/out channels" 1x1, and the sum saves a concat tensor.  It also returns
    the per-cell mass, because the value head pools with it and recomputing the
    policy branch for that was 3 extra layers per evaluation.
    """

    def __init__(self, channels, globals_=GLOBALS):
        super().__init__()
        self.bn = nn.BatchNorm2d(channels)
        self.cell = nn.Conv2d(channels, POLICY_CHANNELS, 1, bias=True)
        self.cell_out = nn.Conv2d(POLICY_CHANNELS, DIGITS, 1, bias=True)
        self.glob_in = nn.Linear(globals_, POLICY_CHANNELS)
        self.glob_out = nn.Linear(POLICY_CHANNELS, DIGITS)
        self.digit_bias = nn.Linear(globals_, DIGITS)

    def forward(self, h, global_features):
        y = F.mish(self.cell(F.mish(self.bn(h))))
        per_cell = self.cell_out(y)                            # [B,9,9,9]
        mass = F.mish(self.glob_in(global_features))
        # The digit bias and the pooled branch are the same on every cell.
        out = per_cell.permute(0, 2, 3, 1)
        out = out + self.glob_out(mass)[:, None, None, :]
        out = out + self.digit_bias(global_features)[:, None, None, :]
        return out.reshape(out.shape[0], POLICY), per_cell.sum(dim=1).flatten(1)


class ValueHead(nn.Module):
    """Three pools of a 96-channel map, not the average of one channel.

    mean / max / policy-weighted.  The third is the interesting one: it weights
    cells by where the policy intends to play, the cheapest way to let the
    network express "this cell matters more" without an attention pool.
    """

    def __init__(self, channels, globals_=GLOBALS, value_channels=VALUE_CHANNELS):
        super().__init__()
        self.bn = nn.BatchNorm2d(channels)
        self.conv = nn.Conv2d(channels, value_channels, 1, bias=True)
        # The pooled vector mixes a mean, a max and a policy-weighted mean, whose
        # scales differ by an order of magnitude.  Without this the fresh net
        # starts at sigmoid(-7) and the head has no gradient to climb out with.
        self.zn = nn.BatchNorm1d(3 * value_channels + globals_)
        self.fc1 = nn.Linear(3 * value_channels + globals_, VALUE_HIDDEN)
        self.out = nn.Linear(VALUE_HIDDEN, 1)
        self.score = nn.Linear(VALUE_HIDDEN, 1)

    def forward(self, h, global_features, cell_mass):
        v = self.conv(F.mish(self.bn(h)))                      # [B,V,9,9]
        flat = v.flatten(2)
        mean = flat.mean(dim=2)
        peak = flat.max(dim=2).values
        weights = torch.softmax(cell_mass, dim=1)              # [B,81]
        weighted = torch.bmm(flat, weights.unsqueeze(2)).squeeze(2)
        z = torch.cat([mean, peak, weighted, global_features], dim=1)
        z = F.mish(self.fc1(self.zn(z)))
        return torch.sigmoid(self.out(z)).squeeze(1), torch.tanh(self.score(z)).squeeze(1)


class NbtftNet(nn.Module):
    """Stem -> alternating nbt/attention -> two heads, same contract as ResNet.

    `forward(x, global_features)` returns `(policy_logits [B,729], value [B],
    score [B])`, exactly like `train_resnet.ResNet` with its score head on, so
    the trainer's loss, the shard reader and `bench_arch.py` need no changes.
    """

    def __init__(self, channels=CHANNELS, mid=MID, trunk=TRUNK, heads=HEADS,
                 input_planes=PLANES, globals_=GLOBALS):
        super().__init__()
        self.channels = int(channels)
        self.mid = int(mid)
        self.trunk = tuple(trunk)
        self.stem_conv = nn.Conv2d(input_planes, channels, 1, bias=False)
        self.stem_bn = nn.BatchNorm2d(channels)
        # Global features enter the trunk at layer 0, not only at the heads: the
        # hand constraint is what every cell's value depends on.
        self.stem_global = nn.Linear(globals_, channels)
        blocks = []
        for kind in self.trunk:
            if kind == "nbt":
                blocks.append(NbtBlock(channels, mid))
            elif kind == "tf":
                blocks.append(AttentionBlock(channels, heads))
            else:
                raise ValueError(f"unknown block kind {kind!r}")
        self.blocks = nn.ModuleList(blocks)
        self.policy_head = PolicyHead(channels, globals_)
        self.value_head = ValueHead(channels, globals_)

    def trunk_features(self, x, global_features):
        h = F.mish(self.stem_bn(self.stem_conv(x)))
        h = h + self.stem_global(global_features)[:, :, None, None]
        for block in self.blocks:
            h = block(h)
        return h

    def forward(self, x, global_features):
        h = self.trunk_features(x, global_features)
        logits, cell_mass = self.policy_head(h, global_features)
        value, score = self.value_head(h, global_features, cell_mass)
        return logits, value, score


def fixed_scale_init(model):
    """Initialisation that does not need normalisation layers.

    Every residual branch ends with a projection; scaling those projections by
    1/sqrt(2 * branches) keeps the sum of eight branches from growing with
    depth, which is what BatchNorm was doing implicitly (it is also the GPT-2
    residual scaling, applied to both the nbt and the attention branches).
    Everything else is He scaling (sqrt(2/fan_in) for Mish).  Calibrating this
    against the preflight baseline is the same check the learning rate gets:
    on the shipping 6-block trunk the same activation scale came out at 4.5x,
    which put the fresh value head at sigmoid(-7).
    """
    branches = sum(1 for b in model.blocks if isinstance(b, NbtBlock))
    branches += 2 * sum(1 for b in model.blocks if isinstance(b, AttentionBlock))
    scale = 1.0 / math.sqrt(2.0 * max(1, branches))
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            fan_in = module.weight[0].numel()
            with torch.no_grad():
                module.weight.normal_(0.0, math.sqrt(2.0 / fan_in))
            if getattr(module, "bias", None) is not None:
                with torch.no_grad():
                    module.bias.zero_()
    with torch.no_grad():
        for block in model.blocks:
            if isinstance(block, NbtBlock):
                block.up.weight.mul_(scale)
            elif isinstance(block, AttentionBlock):
                block.out.weight.mul_(scale)
                block.ff2.weight.mul_(scale)
        # A fresh 729-way policy should be near uniform, not a random digit
        # preference, and a fresh value should sit at 0.5: at init the heads
        # have no information, and a saturated sigmoid is a flat gradient.
        # Scaled to 0.1 rather than zeroed so every parameter still receives a
        # gradient on the first step (a zeroed output layer leaves the whole
        # value branch with zero grad until its weights move).
        model.policy_head.cell_out.weight.mul_(0.1)
        model.policy_head.glob_out.weight.mul_(0.1)
        model.policy_head.digit_bias.weight.mul_(0.1)
        model.value_head.out.weight.mul_(0.1)
        model.value_head.score.weight.mul_(0.1)
    return model


def layer_count(model):
    """Sequential conv/linear/norm layers per evaluation: the cost driver."""
    return sum(1 for m in model.modules()
               if isinstance(m, (nn.Conv2d, nn.Linear, nn.BatchNorm1d, nn.BatchNorm2d,
                                 nn.LayerNorm)))


def macs_per_eval(model):
    """Multiply-accumulates for one position, counted from the module shapes."""
    total = [0]

    def hook(module, inputs, output):
        if isinstance(module, nn.Conv2d):
            fan_in = module.in_channels // module.groups * module.kernel_size[0] * module.kernel_size[1]
        else:
            fan_in = module.in_features
        total[0] += output.numel() * fan_in

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, (nn.Conv2d, nn.Linear))]
    try:
        # Batch 2, not 1: BatchNorm in train mode refuses a single row per
        # channel, and this helper is called on a freshly built (train-mode) net.
        with torch.no_grad():
            model(torch.zeros(2, PLANES, 9, 9), torch.zeros(2, GLOBALS))
    finally:
        for handle in handles:
            handle.remove()
    return total[0] // 2
