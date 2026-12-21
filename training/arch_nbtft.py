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

The trainer selects this architecture with `train_model.py --arch nbtft`.
SHUYINN5 serialization here matches the engine reader in `engine/src/nn_v5.cpp`.
"""
import math
import struct
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PLANES = 37
CONTROL_PLANES = 40
ABSOLUTE_OWNERSHIP_PLANES = 41
LEGACY_ABSOLUTE_OWNERSHIP_PLANES = 42
ABSOLUTE_BALANCE_PLANES = 42
GLOBALS = 24
ABSOLUTE_OWNERSHIP_GLOBALS = 25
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
# Head widths, set against the Go models rather than by taste.  KataGo's b6c96
# uses a 32-channel policy head on a 96-channel trunk and a 96-wide value outlet
# (3 pools of 32); we were at 32 on a 256-channel trunk and 312 wide, i.e. a
# 12% policy funnel where Go has 33%.  The external 18.6M model is wider still.
WIDE_TRUNK = ("nbt2",) * 4 + ("tf",) + ("nbt2",) * 4 + ("tf",) + ("nbt2",) * 3 + ("tf", "nbt2")
WIDE_CHANNELS, WIDE_MID = 512, 256
WIDE_POLICY, WIDE_POOL, WIDE_HIDDEN = 128, 256, 512

POLICY_CHANNELS = 64
VALUE_CHANNELS = 128
VALUE_HIDDEN = 128
# The value head's width: one pooled number per value channel, plus the globals.
# It used to be five pools wide (mean / max / min / std / policy-weighted); see
# ValueHead for why that went away.
VALUE_WIDTH = VALUE_CHANNELS + GLOBALS
# 0 = opponent control, 1 = neutral, 2 = mover control.
OWN_CLASSES = 3
LEGACY_OWN_CLASSES = 19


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


class NestedNbtBlock(nn.Module):
    """NbtBlock plus the two things every reference trunk has and this one did not.

    1) An *inner* residual inside the bottleneck.  Measured on the 6-block
       s850859 trunk, the first and third blocks had degenerated into near
       identity maps (cos(in,out) 0.96, |delta|/|x| 0.28) while the last block
       rewrote its input (|delta|/|x| 1.06, |out| = 1.62|x|): with no inner path
       the network has nowhere to put a gentle correction, so the work piles up
       at the end where the next layer can still fix it.  KataGo's nbt and the
       Numerith onnx both carry an inner residual for this reason.
    2) Normalisation after every convolution.  Nothing can fold a BatchNorm into
       a *residual sum*, but every BN here sits directly after a convolution and
       before the nonlinearity, so `v5_tensors` folds it into that convolution's
       weight/bias (`W' = a*W`, `b' = a*(c - mean) + beta`).  The file layout,
       the engine's reader and the tensor order therefore do not change: kind 1
       in the header is the only difference, and it tells the forward pass to add
       the inner residual.

    Shape, with y the bottleneck activation:

        y   = mish(bn_down(down(mish(x))))
        z   = mish(bn2(conv2(mish(bn1(conv1(y))))))
        out = x + bn_up(up(y + z))
    """

    def __init__(self, channels, mid):
        super().__init__()
        self.down = nn.Conv2d(channels, mid, 1, bias=True)
        self.bn_down = nn.BatchNorm2d(mid)
        self.conv1 = nn.Conv2d(mid, mid, 3, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, mid, 3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(mid)
        self.up = nn.Conv2d(mid, channels, 1, bias=True)
        self.bn_up = nn.BatchNorm2d(channels)

    def forward(self, x):
        y = F.mish(self.bn_down(self.down(F.mish(x))))
        z = F.mish(self.bn2(self.conv2(F.mish(self.bn1(self.conv1(y))))))
        y = y + z
        return x + self.bn_up(self.up(y))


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
    """Self attention over the 81 cells with a learned relative bias.

    Pre-LN on both branches, no trailing norm:
        x += out(attention(ln1(x)))
        x += ff2(mish(ff1(ln2(x))))
    ln2 normalises the sum and feeds only the FFN; the residual keeps the
    un-normalised values.  (The first draft of this block was post-LN, and the
    C++ port faithfully copied the docstring instead of the code -- three
    parity failures before the block was read line by line.)

    Attention is cheap at this board size: 81 tokens is 6,561 pairs and the
    kernel is a batched 81x81x32 matmul.  The bias is a 17x17 table per head
    (2,312 parameters), not the external model's smolgen, which spends a
    384-dim MLP generating the same table dynamically.  If a static table turns
    out to be the limitation, smolgen replaces `self.bias` and nothing else.
    """

    def __init__(self, channels, heads=HEADS, ffn=2, globals_=GLOBALS):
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
        # Go's models re-inject the global vector at every pooling block, not only
        # at the stem: the hand constraint is not a one-time context, it is what
        # every later layer is conditioned on.
        self.glob_proj = nn.Linear(globals_, channels)
        index_r, index_c = relative_bias_index(9, 9)
        self.register_buffer("index_r", index_r)
        self.register_buffer("index_c", index_c)

    def forward(self, x, global_features=None):
        b, c, h, w = x.shape
        if global_features is not None:
            x = x + self.glob_proj(global_features)[:, :, None, None]
        tokens = x.flatten(2).transpose(1, 2)                 # [B, 81, C]
        return self.forward_tokens(tokens).transpose(1, 2).reshape(b, c, h, w)

    def project_qkv(self, x):
        return self.q(x), self.k(x), self.v(x)

    def forward_tokens(self, tokens):
        b, n, c = tokens.shape
        q, k, v = (t.reshape(b, n, self.heads, self.unit).transpose(1, 2)
                   for t in self.project_qkv(self.ln1(tokens)))
        bias = self.bias[:, self.index_r, self.index_c].view(self.heads, n, n)
        if isinstance(self, BottleneckAttention) and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
            # The memory-efficient SDPA kernel requires an aligned attention bias stride.
            bias = F.pad(bias.to(q.dtype), (0, (-n) % 8))[..., :n]
            attention = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.unsqueeze(0))
        else:
            scores = q @ k.transpose(-2, -1) / self.unit ** 0.5 + bias.unsqueeze(0)
            attention = torch.softmax(scores, dim=-1) @ v
        attended = attention.transpose(1, 2).reshape(b, n, c)
        tokens = tokens + self.out(attended)
        tokens = tokens + self.feed_forward(self.ln2(tokens))
        return tokens


    def feed_forward(self, x):
        return self.ff2(F.mish(self.ff1(x)))


class BottleneckAttention(AttentionBlock):
    def __init__(self, channels, heads, globals_=GLOBALS):
        super().__init__(channels, heads, ffn=3, globals_=globals_)
        self.ln1 = nn.RMSNorm(channels, eps=1e-5)
        self.ln2 = nn.RMSNorm(channels, eps=1e-5)
        self.gate = nn.Linear(channels, 3 * channels)

    def project_qkv(self, x):
        layers = (self.q, self.k, self.v)
        return F.linear(x, torch.cat([layer.weight for layer in layers]),
                        torch.cat([layer.bias for layer in layers])).chunk(3, dim=-1)

    def feed_forward(self, x):
        up, gate = F.linear(x, torch.cat((self.ff1.weight, self.gate.weight)),
                           torch.cat((self.ff1.bias, self.gate.bias))).chunk(2, dim=-1)
        return self.ff2(up * F.silu(gate))


class NestedTransformer(nn.Module):
    def __init__(self, channels, mid, heads, globals_=GLOBALS):
        super().__init__()
        self.down_norm = nn.RMSNorm(channels, eps=1e-5)
        self.down = nn.Conv2d(channels, mid, 1)
        self.layers = nn.ModuleList(BottleneckAttention(mid, heads, globals_) for _ in range(3))
        self.up_norm = nn.RMSNorm(mid, eps=1e-5)
        self.up = nn.Conv2d(mid, channels, 1)

    def forward(self, x, globals_):
        tokens = x.flatten(2).transpose(1, 2).contiguous()
        return self.forward_tokens(tokens, globals_).transpose(1, 2).reshape(x.shape)

    def forward_tokens(self, x, globals_):
        h = F.linear(F.silu(self.down_norm(x)), self.down.weight.flatten(1), self.down.bias)
        for layer in self.layers:
            h = layer.forward_tokens(h + layer.glob_proj(globals_)[:, None, :])
        return x + F.linear(F.silu(self.up_norm(h)), self.up.weight.flatten(1), self.up.bias)

    def file_parameters(self):
        yield self.down_norm.weight
        yield self.down.weight
        yield self.down.bias
        yield self.up_norm.weight
        yield self.up.weight
        yield self.up.bias
        for layer in self.layers:
            yield layer.glob_proj.weight
            yield layer.glob_proj.bias
            yield layer.ln1.weight
            yield layer.ln2.weight
            for proj in (layer.q, layer.k, layer.v, layer.out, layer.ff1, layer.ff2, layer.gate):
                yield proj.weight
                yield proj.bias
            yield layer.bias


class PolicyHead(nn.Module):
    """Cell features 256 -> 64, pooled globals 24 -> 64, combine, norm, act, 9.

    `conv1x1(concat(cell, pooled))` is exactly `conv1x1(cell) + conv1x1(pooled)`,
    so the two branches are summed instead of concatenated: the engine already
    owns "different in/out channels" 1x1 and the sum saves a concat tensor.

    The difference from the first draft is the `mix` BatchNorm.  Adding the
    pooled vector straight onto the output logits makes the global context a
    constant offset per digit -- it can never change *which cell* is preferred.
    Go's policy head normalises and activates after combining the two, and that
    non-linearity is the interaction.
    """

    def __init__(self, channels, globals_=GLOBALS, width=POLICY_CHANNELS):
        super().__init__()
        self.bn = nn.BatchNorm2d(channels)
        self.cell = nn.Conv2d(channels, width, 1, bias=True)
        self.glob_in = nn.Linear(globals_, width)
        self.mix = nn.BatchNorm2d(width)
        self.cell_out = nn.Conv2d(width, DIGITS, 1, bias=True)
        self.digit_bias = nn.Linear(globals_, DIGITS)

    def forward(self, h, global_features):
        y = F.mish(self.cell(F.mish(self.bn(h))))               # [B,64,9,9]
        pooled = self.glob_in(global_features)[:, :, None, None]
        z = F.mish(self.mix(y + pooled))
        per_cell = self.cell_out(z)                             # [B,9,9,9]
        # The digit bias is the same on every cell; it is what lets A move the
        # digit preference without moving the cell preference.
        out = per_cell.permute(0, 2, 3, 1) + self.digit_bias(global_features)[:, None, None, :]
        return out.reshape(out.shape[0], POLICY)


class ValueHead(nn.Module):
    """Mean pool of a 128-channel map, then the globals, then two linears.

    This is KataGo's head: conv to a few dozen channels, average over the board,
    concatenate the global vector, and read the value off a small MLP.  It
    replaces a head that pooled mean / max / min / std / policy-weighted through
    a folded BatchNorm.  Measured on one position and its children, freezing
    those four extra pools removed 84% of the child-value variance (0.237 ->
    0.037): a max or a min over 81 cells answers "what is the sharpest corner of
    this board", so a search that averages children built from different noisy
    corners gets a number that moves for reasons the position does not.  A value
    head has to summarise the position, not describe its dispersion.

    The globals stay in.  KataGo concatenates its global features into this head
    too, and they are the only path by which A reaches the value without going
    through 51 layers first.
    """

    def __init__(self, channels, globals_=GLOBALS, value_channels=VALUE_CHANNELS):
        super().__init__()
        self.bn = nn.BatchNorm2d(channels)
        self.conv = nn.Conv2d(channels, value_channels, 1, bias=True)
        width = value_channels + globals_
        self.fc1 = nn.Linear(width, VALUE_HIDDEN)
        self.out = nn.Linear(VALUE_HIDDEN, 1)
        self.score = nn.Linear(VALUE_HIDDEN, 1)

    def forward(self, h, global_features):
        v = self.conv(F.mish(self.bn(h)))                       # [B,V,9,9]
        pooled = v.flatten(2).mean(dim=2)                       # [B,V]
        z = F.mish(self.fc1(torch.cat([pooled, global_features], dim=1)))
        return torch.sigmoid(self.out(z)).squeeze(1), torch.tanh(self.score(z)).squeeze(1)


class WideValueHead(nn.Module):
    def __init__(self, channels, globals_):
        super().__init__()
        self.bn = nn.BatchNorm2d(channels)
        self.conv = nn.Conv2d(channels, WIDE_POOL, 1)
        width = channels + WIDE_POOL + globals_
        self.fc1 = nn.Linear(width, WIDE_HIDDEN)
        self.out = nn.Linear(WIDE_HIDDEN, 1)
        self.score_fc1 = nn.Linear(width, WIDE_HIDDEN)
        self.score = nn.Linear(WIDE_HIDDEN, 1)
        self.search_value_head = None
        self.search_error_head = None

    def enable_search_value(self, with_error):
        self.search_value_head = nn.Linear(WIDE_HIDDEN, 1)
        if with_error:
            self.search_error_head = nn.Linear(WIDE_HIDDEN, 1)

    def forward(self, h, global_features):
        h = F.mish(self.bn(h))
        projected = F.mish(self.conv(h))
        z = torch.cat((h.mean(dim=(2, 3)), projected.mean(dim=(2, 3)), global_features), dim=1)
        hidden = F.mish(self.fc1(z))
        outputs = (self.out(hidden).sigmoid().squeeze(1),
                   self.score(F.mish(self.score_fc1(z))).tanh().squeeze(1))
        if self.search_value_head is not None:
            search_value = self.search_value_head(hidden).sigmoid().squeeze(1)
            outputs += (search_value,)
        if self.search_error_head is not None:
            error = self.search_error_head(hidden).float().sigmoid().squeeze(1)
            outputs += (error,)
        return outputs


class OwnershipHead(nn.Module):
    """Predicts each cell's terminal scoring control in the mover's frame."""

    def __init__(self, channels, classes=OWN_CLASSES):
        super().__init__()
        if classes not in (OWN_CLASSES, LEGACY_OWN_CLASSES):
            raise ValueError(f"unsupported ownership class count: {classes}")
        self.bn = nn.BatchNorm2d(channels)
        self.conv = nn.Conv2d(channels, classes, 1, bias=True)

    def forward(self, h):
        return self.conv(F.mish(self.bn(h)))


class NbtftNet(nn.Module):
    """NBT/attention trunk with policy, value, score, and final-board outputs."""

    def __init__(self, channels=CHANNELS, mid=MID, trunk=TRUNK, heads=HEADS,
                 input_planes=PLANES, globals_=GLOBALS, ownership_classes=OWN_CLASSES, wide_heads=False):
        super().__init__()
        self.channels = int(channels)
        self.mid = int(mid)
        self.trunk = tuple(trunk)
        self.heads = int(heads)
        # 5x5 stem, like Go's models: the first layer sees a 5x5 neighbourhood
        # instead of one cell.  It costs 236k parameters here against 85k for a
        # 3x3, which is 9% of the model, and it buys a receptive field at layer 0
        # that a 3x3 stem only reaches after two more convolutions.
        self.stem_conv = nn.Conv2d(input_planes, channels, 5, padding=2, bias=False)
        self.stem_bn = nn.BatchNorm2d(channels)
        # Global features enter the trunk at layer 0, not only at the heads: the
        # hand constraint is what every cell's value depends on.
        self.stem_global = nn.Linear(globals_, channels)
        blocks = []
        for kind in self.trunk:
            if kind == "nbt":
                blocks.append(NbtBlock(channels, mid))
            elif kind == "nbt2":
                blocks.append(NestedNbtBlock(channels, mid))
            elif kind == "nbt3tf":
                blocks.append(NestedTransformer(channels, mid, heads, globals_))
            elif kind == "tf":
                blocks.append(AttentionBlock(channels, heads, globals_=globals_))
            else:
                raise ValueError(f"unknown block kind {kind!r}")
        self.blocks = nn.ModuleList(blocks)
        self.nested_transformer = "nbt3tf" in self.trunk
        if self.nested_transformer and (self.trunk != ("nbt3tf",) * 8 or
                (input_planes, globals_) not in ((CONTROL_PLANES, GLOBALS),
                                                 (LEGACY_ABSOLUTE_OWNERSHIP_PLANES, GLOBALS),
                                                 (ABSOLUTE_OWNERSHIP_PLANES, ABSOLUTE_OWNERSHIP_GLOBALS),
                                                 (ABSOLUTE_BALANCE_PLANES, ABSOLUTE_OWNERSHIP_GLOBALS)) or
                (channels, mid, heads, ownership_classes) != (768, 256, 8, 3)
                or not wide_heads):
            raise ValueError("invalid nested Transformer architecture")
        self.wide_heads = wide_heads
        self.policy_head = PolicyHead(channels, globals_, WIDE_POLICY if wide_heads else POLICY_CHANNELS)
        self.value_head = WideValueHead(channels, globals_) if wide_heads else ValueHead(channels, globals_)
        self.ownership_head = OwnershipHead(channels, ownership_classes)


    def trunk_features(self, x, global_features):
        h = F.mish(self.stem_bn(self.stem_conv(x)))
        h = h + self.stem_global(global_features)[:, :, None, None]
        if self.nested_transformer:
            shape = h.shape
            h = h.flatten(2).transpose(1, 2).contiguous()
            for block in self.blocks:
                h = block.forward_tokens(h, global_features)
            return h.transpose(1, 2).reshape(shape)
        for block in self.blocks:
            h = block(h, global_features) if isinstance(block, AttentionBlock) else block(h)
        return h

    def forward(self, x, global_features):
        h = self.trunk_features(x, global_features)
        logits = self.policy_head(h, global_features)
        value, score, *auxiliary = self.value_head(h, global_features)
        return (logits, value, score, self.ownership_head(h), *auxiliary)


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
    branches = sum(1 for b in model.blocks if isinstance(b, (NbtBlock, NestedNbtBlock)))
    branches += 2 * sum(1 for b in model.blocks if isinstance(b, AttentionBlock))
    branches += sum(isinstance(b, NestedTransformer) for b in model.blocks)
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
            if isinstance(block, (NbtBlock, NestedNbtBlock)):
                block.up.weight.mul_(scale)
            elif isinstance(block, NestedTransformer):
                block.up.weight.mul_(scale)
                for layer in block.layers:
                    layer.out.weight.mul_(1 / math.sqrt(6))
                    layer.ff2.weight.mul_(1 / math.sqrt(6))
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
    """Count convolution, linear and attention matrix MACs per position."""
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
            model(torch.zeros(2, model.stem_conv.in_channels, 9, 9),
                  torch.zeros(2, model.stem_global.in_features))
    finally:
        for handle in handles:
            handle.remove()
    macs = total[0] // 2
    for module in model.modules():
        if isinstance(module, NestedTransformer):
            # The two pointwise projections are applied via F.linear.
            macs += 2 * CELLS * module.down.in_channels * module.down.out_channels
        if isinstance(module, AttentionBlock):
            channels = module.heads * module.unit
            macs += 2 * CELLS * CELLS * channels  # QK^T and AV
            if isinstance(module, BottleneckAttention):
                # F.linear fuses Q/K/V and FFN up/gate. The output and down
                # projections still call their modules and are counted above.
                macs += CELLS * (
                    module.q.weight.numel() + module.k.weight.numel() + module.v.weight.numel()
                    + module.ff1.weight.numel() + module.gate.weight.numel())
    return macs


# --------------------------------------------------------------------- format --
#
# SHUYINN5, little-endian throughout:
#
#   magic[8] "SHUYINN5"
#   u32 version, input_planes, globals, channels, mid, blocks, attention
#   Version 7 fixes the policy/pool/hidden widths at 128/256/512; its
#   pooled vector is [trunk mean, Mish(projection) mean, globals].
#   u32 kind_bits   two bits per block, low block first: 0 = nbt, 2 = attention
#   u32 flags       bit 0 = score head, bits 8..15 = stem kernel size
#   u8  ruleset, u8 feature_version, u16 heads
#
# Then the tensors, in the order `v5_tensors` yields them. Version 7 adds
# score_fc1 weight and bias immediately before the scalar score projection.
# Every convolution is
# stored as PyTorch does it (out, in, ky, kx, row-major) and every Linear as
# (out, in), so the reader can copy floats and never transposes anything.  The
# stem kernel size is in the header because it changes the first tensor's length
# from C*planes to C*planes*k*k, and a reader that guessed wrong would read the
# rest of the file at the wrong offset.
#
# BatchNorm is written folded: (scale, bias) with scale = gamma / sqrt(var + eps)
# and bias = beta - mean * scale, computed from the running statistics.  That is
# the whole reason the inference path has no norm layers there; the LayerNorms in
# the attention blocks are written raw because nothing can fold them.
HEADER_SIZE = 48
VERSION = 6
WIDE_VERSION = 7
NESTED_TF_VERSION = 8
SEARCH_ERROR_VERSION = 9
WIDE_SEARCH_ERROR_VERSION = 10
NESTED_TF_TRUNK = ("nbt3tf",) * 8
KIND_NBT = 0
# Nested bottleneck: same four convolution tensors as KIND_NBT (so the file
# layout and the reader are unchanged), but the forward pass keeps the bottleneck
# output as an inner residual.  The BatchNorm layers are folded into those four
# convolutions on export, so nothing new is written.
KIND_NBT_NESTED = 1
KIND_ATTENTION = 2
FLAG_SCORE = 1
FLAG_OWNERSHIP = 1 << 1
FLAG_TERRITORY = 1 << 2
FEATURE_VERSION = 1
CONTROL_FEATURE_VERSION = 2
FEATURE_VERSIONS = {CONTROL_PLANES: CONTROL_FEATURE_VERSION,
                    LEGACY_ABSOLUTE_OWNERSHIP_PLANES: 3,
                    ABSOLUTE_OWNERSHIP_PLANES: 4}


def valid_global_width(planes, globals_):
    if planes == ABSOLUTE_OWNERSHIP_PLANES:
        return globals_ == ABSOLUTE_OWNERSHIP_GLOBALS
    if has_absolute_balance(planes, globals_):
        return True
    return globals_ in (22, GLOBALS)


def has_absolute_balance(planes, globals_):
    return (planes, globals_) == (ABSOLUTE_BALANCE_PLANES, ABSOLUTE_OWNERSHIP_GLOBALS)


def feature_version(planes, globals_):
    return 5 if has_absolute_balance(planes, globals_) else FEATURE_VERSIONS.get(planes, FEATURE_VERSION)


def can_expand_globals(planes, globals_, new_planes, new_globals):
    return (globals_ == GLOBALS and planes in (CONTROL_PLANES, LEGACY_ABSOLUTE_OWNERSHIP_PLANES)
            and (new_planes, new_globals) == (ABSOLUTE_OWNERSHIP_PLANES, ABSOLUTE_OWNERSHIP_GLOBALS))
STEM_KERNEL = 5


def _affine(module):
    """BatchNorm/2d running stats -> (scale, bias), the affine it really is."""
    scale = module.weight.detach() / torch.sqrt(module.running_var.detach() + module.eps)
    bias = module.bias.detach() - module.running_mean.detach() * scale
    return scale, bias


def _flat(tensor):
    return tensor.detach().cpu().to(torch.float32).contiguous().flatten()


def _fold_into(conv, bn):
    """Fold BatchNorm after `conv` into that convolution's own weight and bias.

    y = conv(x) then bn(y) is the affine  a * (W x + c) + b  with a = gamma/sigma
    and b = beta - mean * a, so it is exactly the convolution (a*W, a*(c-mean)+beta).
    Doing it this way -- rather than writing separate scale/bias tensors -- keeps
    the file layout, the tensor order and the engine's reader untouched.
    """
    scale, bias = _affine(bn)
    weight = conv.weight.detach() * scale.reshape(-1, 1, 1, 1)
    shifted = (conv.bias.detach() - bn.running_mean.detach()) * scale + bn.bias.detach()
    return weight, shifted


def v5_tensors(model):
    """Yield (name, tensor) in file order.  The C++ reader mirrors this list."""
    yield "stem.conv", _flat(model.stem_conv.weight)
    scale, bias = _affine(model.stem_bn)
    yield "stem.bn.scale", _flat(scale)
    yield "stem.bn.bias", _flat(bias)
    yield "stem.global", _flat(model.stem_global.weight)
    yield "stem.global.bias", _flat(model.stem_global.bias)
    for index, block in enumerate(model.blocks):
        if isinstance(block, NestedTransformer):
            for slot, parameter in enumerate(block.file_parameters()):
                yield f"blocks.{index}.{slot}", _flat(parameter)
        elif isinstance(block, NestedNbtBlock):
            norms = {"down": block.bn_down, "conv1": block.bn1,
                     "conv2": block.bn2, "up": block.bn_up}
            for name in ("down", "conv1", "conv2", "up"):
                weight, bias = _fold_into(getattr(block, name), norms[name])
                yield f"blocks.{index}.{name}", _flat(weight)
                yield f"blocks.{index}.{name}.bias", _flat(bias)
        elif isinstance(block, NbtBlock):
            for name in ("down", "conv1", "conv2", "up"):
                yield f"blocks.{index}.{name}", _flat(getattr(block, name).weight)
                yield f"blocks.{index}.{name}.bias", _flat(getattr(block, name).bias)
        else:
            yield f"blocks.{index}.glob_proj", _flat(block.glob_proj.weight)
            yield f"blocks.{index}.glob_proj.bias", _flat(block.glob_proj.bias)
            for name in ("ln1", "ln2"):
                norm = getattr(block, name)
                yield f"blocks.{index}.{name}.gamma", _flat(norm.weight)
                yield f"blocks.{index}.{name}.beta", _flat(norm.bias)
            for name in ("q", "k", "v", "out", "ff1", "ff2"):
                layer = getattr(block, name)
                yield f"blocks.{index}.{name}", _flat(layer.weight)
                yield f"blocks.{index}.{name}.bias", _flat(layer.bias)
            yield f"blocks.{index}.bias", _flat(block.bias)
    head = model.policy_head
    scale, bias = _affine(head.bn)
    yield "policy.bn.scale", _flat(scale)
    yield "policy.bn.bias", _flat(bias)
    yield "policy.cell", _flat(head.cell.weight)
    yield "policy.cell.bias", _flat(head.cell.bias)
    yield "policy.glob_in", _flat(head.glob_in.weight)
    yield "policy.glob_in.bias", _flat(head.glob_in.bias)
    scale, bias = _affine(head.mix)
    yield "policy.mix.scale", _flat(scale)
    yield "policy.mix.bias", _flat(bias)
    yield "policy.cell_out", _flat(head.cell_out.weight)
    yield "policy.cell_out.bias", _flat(head.cell_out.bias)
    yield "policy.digit_bias", _flat(head.digit_bias.weight)
    yield "policy.digit_bias.bias", _flat(head.digit_bias.bias)
    value = model.value_head
    scale, bias = _affine(value.bn)
    yield "value.bn.scale", _flat(scale)
    yield "value.bn.bias", _flat(bias)
    yield "value.conv", _flat(value.conv.weight)
    yield "value.conv.bias", _flat(value.conv.bias)
    yield "value.fc1", _flat(value.fc1.weight)
    yield "value.fc1.bias", _flat(value.fc1.bias)
    yield "value.out", _flat(value.out.weight)
    yield "value.out.bias", _flat(value.out.bias)
    if model.wide_heads:
        yield "value.score_fc1", _flat(value.score_fc1.weight)
        yield "value.score_fc1.bias", _flat(value.score_fc1.bias)
    yield "value.score", _flat(value.score.weight)
    yield "value.score.bias", _flat(value.score.bias)
    own = model.ownership_head
    scale, bias = _affine(own.bn)
    yield "own.bn.scale", _flat(scale)
    yield "own.bn.bias", _flat(bias)
    # Older engines skip a fixed 19-class tail.
    padding = LEGACY_OWN_CLASSES - own.conv.out_channels
    yield "own.conv", F.pad(_flat(own.conv.weight), (0, padding * model.channels))
    yield "own.conv.bias", F.pad(_flat(own.conv.bias), (0, padding))


def save_v5(model, path, ruleset=2):
    """Write the weights in the SHUYINN5 layout the engine reads.

    The header is fixed-width on purpose: a variable-length block list is the
    kind of thing that reads correctly until someone changes a block count.
    """
    attention = sum(3 if isinstance(block, NestedTransformer) else isinstance(block, AttentionBlock)
                    for block in model.blocks)
    blocks = len(model.blocks)
    if blocks > 16:
        raise ValueError(f"{blocks} blocks does not fit the 2-bit kind field")
    kinds = 0
    for index, block in enumerate(model.blocks):
        if isinstance(block, NestedTransformer):
            kind = 3
        elif isinstance(block, AttentionBlock):
            kind = KIND_ATTENTION
        elif isinstance(block, NestedNbtBlock):
            kind = KIND_NBT_NESTED
        else:
            kind = KIND_NBT
        kinds |= kind << (2 * index)
    # bit 0 is the score head (always on in v5); bits 8..15 carry the stem kernel
    # size, which changes the length of the first tensor.
    flags = FLAG_SCORE | FLAG_OWNERSHIP | (STEM_KERNEL << 8)
    if model.ownership_head.conv.out_channels == OWN_CLASSES:
        flags |= FLAG_TERRITORY
    planes = model.stem_conv.in_channels
    features = feature_version(planes, model.stem_global.in_features)
    version = NESTED_TF_VERSION if model.nested_transformer else WIDE_VERSION if model.wide_heads else VERSION
    if getattr(model.value_head, "search_error_head", None) is not None:
        version = SEARCH_ERROR_VERSION if model.nested_transformer else WIDE_SEARCH_ERROR_VERSION
    header = b"SHUYINN5" + struct.pack(
        "<IIIIIIII", version, planes, model.stem_global.in_features, model.channels, model.mid,
        blocks, attention, kinds)
    header += struct.pack("<I", flags)
    # The u16 is the head count, not reserved: it decides the size of the
    # relative-bias table, so a reader cannot derive it from the other fields.
    header += struct.pack("<BBH", ruleset, features, model.heads)
    assert len(header) == HEADER_SIZE, len(header)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(header)
        for _, tensor in v5_tensors(model):
            handle.write(tensor.numpy().astype("<f4").tobytes())
        if version in (SEARCH_ERROR_VERSION, WIDE_SEARCH_ERROR_VERSION):
            for head in (model.value_head.search_value_head, model.value_head.search_error_head):
                for parameter in (head.weight, head.bias):
                    handle.write(_flat(parameter).numpy().astype("<f4").tobytes())
    return path


def load_v5(path, model=None):
    """Read a SHUYINN5 file back into an NbtftNet.  The mirror of save_v5.

    BatchNorm is unfolded back into (weight, bias, running_mean, running_var)
    with mean 0 and var 1 - eps, so the forward pass reproduces exactly the
    affine that was written.
    """
    raw = Path(path).read_bytes()
    if raw[:8] != b"SHUYINN5":
        raise ValueError(f"bad magic in {path}: {raw[:8]!r}")
    (version, planes, globals_, channels, mid, blocks, attention, kinds) = \
        struct.unpack_from("<IIIIIIII", raw, 8)
    flags, = struct.unpack_from("<I", raw, 40)
    _, features, heads = struct.unpack_from("<BBH", raw, 44)
    classes = OWN_CLASSES if flags & FLAG_TERRITORY else LEGACY_OWN_CLASSES
    if (version not in (SEARCH_ERROR_VERSION, WIDE_SEARCH_ERROR_VERSION, NESTED_TF_VERSION,
                        WIDE_VERSION, VERSION, 5)
            or planes not in (19, PLANES, CONTROL_PLANES, ABSOLUTE_OWNERSHIP_PLANES,
                              LEGACY_ABSOLUTE_OWNERSHIP_PLANES)
            or not valid_global_width(planes, globals_)):
        raise ValueError(f"unsupported shape v{version} {planes} planes {globals_} globals")
    if features != feature_version(planes, globals_):
        raise ValueError(f"unsupported feature layout {features}")
    _KIND_NAMES = {KIND_NBT: "nbt", KIND_NBT_NESTED: "nbt2", KIND_ATTENTION: "tf", 3: "nbt3tf"}
    codes = [(kinds >> (2 * i)) & 0b11 for i in range(blocks)]
    kinds_list = [_KIND_NAMES.get(code, "nbt") for code in codes]
    if model is None:
        model = NbtftNet(channels=channels, mid=mid, trunk=kinds_list, heads=heads,
                        input_planes=planes, globals_=globals_, ownership_classes=classes,
                        wide_heads=version in (WIDE_VERSION, NESTED_TF_VERSION, SEARCH_ERROR_VERSION, WIDE_SEARCH_ERROR_VERSION))
    expand_globals = can_expand_globals(planes, globals_, model.stem_conv.in_channels,
                                       model.stem_global.in_features)
    if ((model.channels, model.mid, model.heads, model.trunk) != (channels, mid, heads, tuple(kinds_list))
            or (model.stem_global.in_features != globals_ and not expand_globals)):
        raise ValueError("model and warm-start trunk or global features differ")
    if model.wide_heads != (version in (WIDE_VERSION, NESTED_TF_VERSION, SEARCH_ERROR_VERSION, WIDE_SEARCH_ERROR_VERSION)):
        raise ValueError("model and warm-start head layouts differ")
    offset = [HEADER_SIZE]

    def take(count):
        chunk = raw[offset[0]:offset[0] + count * 4]
        if len(chunk) != count * 4:
            raise ValueError(f"truncated after {offset[0]} bytes")
        offset[0] += count * 4
        return torch.frombuffer(bytearray(chunk), dtype=torch.float32).clone()

    def put(parameter, count=None):
        value = take(parameter.numel() if count is None else count)
        parameter.data.copy_(value.view_as(parameter))

    def put_global_weight(parameter):
        if expand_globals:
            parameter.zero_()
            put(parameter[:, :-1])
        else:
            put(parameter)

    def unfold_bn(module):
        module.running_mean.zero_()
        module.running_var.fill_(1.0 - module.eps)
        put(module.weight)
        put(module.bias)

    with torch.no_grad():
        stem = model.stem_conv
        if stem.in_channels == planes:
            put(stem.weight)
        elif (planes, stem.in_channels) in ((PLANES, CONTROL_PLANES),
                                             (CONTROL_PLANES, LEGACY_ABSOLUTE_OWNERSHIP_PLANES),
                                             (CONTROL_PLANES, ABSOLUTE_OWNERSHIP_PLANES)) or (
                planes == ABSOLUTE_OWNERSHIP_PLANES and
                has_absolute_balance(stem.in_channels, model.stem_global.in_features)):
            stem.weight.zero_()
            put(stem.weight[:, :planes])
        elif expand_globals and planes == LEGACY_ABSOLUTE_OWNERSHIP_PLANES:
            weight = take(stem.weight.shape[0] * planes * STEM_KERNEL ** 2)
            stem.weight.copy_(weight.reshape(stem.weight.shape[0], planes, STEM_KERNEL, STEM_KERNEL)[:, :-1])
        else:
            raise ValueError(f"cannot warm start {stem.in_channels} planes from {planes}")
        unfold_bn(model.stem_bn)
        put_global_weight(model.stem_global.weight)
        put(model.stem_global.bias)
        for block in model.blocks:
            if isinstance(block, NestedTransformer):
                projections = {id(layer.glob_proj.weight) for layer in block.layers}
                for parameter in block.file_parameters():
                    if id(parameter) in projections:
                        put_global_weight(parameter)
                    else:
                        put(parameter)
            elif isinstance(block, NestedNbtBlock):
                for name in ("down", "conv1", "conv2", "up"):
                    layer = getattr(block, name)
                    put(layer.weight)
                    put(layer.bias)
                # The file carries the BN already folded into those convolutions,
                # so the in-memory BNs must be the identity for the Python forward
                # to reproduce what the engine computes.  Resetting them here
                # reads nothing: unlike `unfold_bn`, there are no tensors for them
                # in the file.
                for norm in (block.bn_down, block.bn1, block.bn2, block.bn_up):
                    norm.running_mean.zero_()
                    norm.running_var.fill_(1.0 - norm.eps)
                    norm.weight.fill_(1.0)
                    norm.bias.zero_()
            elif isinstance(block, NbtBlock):
                for name in ("down", "conv1", "conv2", "up"):
                    layer = getattr(block, name)
                    put(layer.weight)
                    put(layer.bias)
            else:
                put_global_weight(block.glob_proj.weight)
                put(block.glob_proj.bias)
                for name in ("ln1", "ln2"):
                    norm = getattr(block, name)
                    put(norm.weight)
                    put(norm.bias)
                for name in ("q", "k", "v", "out", "ff1", "ff2"):
                    layer = getattr(block, name)
                    put(layer.weight)
                    put(layer.bias)
                put(block.bias)
        head = model.policy_head
        unfold_bn(head.bn)
        put(head.cell.weight)
        put(head.cell.bias)
        put_global_weight(head.glob_in.weight)
        put(head.glob_in.bias)
        unfold_bn(head.mix)
        put(head.cell_out.weight)
        put(head.cell_out.bias)
        put_global_weight(head.digit_bias.weight)
        put(head.digit_bias.bias)
        value = model.value_head
        unfold_bn(value.bn)
        put(value.conv.weight)
        put(value.conv.bias)
        if version == 5:
            # The old head: five pools of VALUE_CHANNELS plus the globals, with a
            # folded BatchNorm over that vector.  Read past it and leave the new
            # head at its initialisation -- the trunk, policy and ownership
            # tensors are unchanged, which is what makes a warm start from an
            # older generation worth doing.
            old_width = 5 * VALUE_CHANNELS + GLOBALS
            take(2 * old_width)
            take(VALUE_HIDDEN * old_width + VALUE_HIDDEN)
        else:
            put_global_weight(value.fc1.weight)
            put(value.fc1.bias)
        put(value.out.weight)
        put(value.out.bias)
        if model.wide_heads:
            put_global_weight(value.score_fc1.weight)
            put(value.score_fc1.bias)
        put(value.score.weight)
        put(value.score.bias)
        own = model.ownership_head
        if flags & FLAG_OWNERSHIP:
            if own.conv.out_channels == classes:
                unfold_bn(own.bn)
                put(own.conv.weight)
                offset[0] += (LEGACY_OWN_CLASSES - classes) * channels * 4
                put(own.conv.bias)
                offset[0] += (LEGACY_OWN_CLASSES - classes) * 4
            else:
                offset[0] += (2 * channels + LEGACY_OWN_CLASSES * (channels + 1)) * 4
        if version in (SEARCH_ERROR_VERSION, WIDE_SEARCH_ERROR_VERSION):
            if model.value_head.search_error_head is None:
                rng_state = torch.random.get_rng_state()
                model.value_head.enable_search_value(with_error=True)
                model.value_head.to(model.stem_conv.weight.device)
                torch.random.set_rng_state(rng_state)
            for head in (model.value_head.search_value_head, model.value_head.search_error_head):
                put(head.weight)
                put(head.bias)
    if offset[0] != len(raw):
        raise ValueError(f"unexpected file size in {path}: got {len(raw)}, expected {offset[0]}")
    # Eval mode is part of what the file means: the BatchNorms were written as
    # their folded affine, and train mode would ignore that affine and use batch
    # statistics instead.  A training script must call .train() explicitly.
    return model.eval()
