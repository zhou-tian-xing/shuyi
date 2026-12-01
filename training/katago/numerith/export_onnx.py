"""Export a shuyi (numerith) model to ONNX and check it against PyTorch.

This is the contract every inference backend has to implement: the two inputs and
the fifteen head tensors, exactly as the vendored model produces them.  Keeping
the export *here* rather than in the engine means the engine never has to know
how the network is built.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from katago.train import modelconfigs  # noqa: E402
from katago.train.model_pytorch import Model  # noqa: E402
from numerith import spec  # noqa: E402

INPUT_NAMES = ["binaryInputNCHW", "globalInputNC"]
OUTPUT_NAMES = [
    "policy", "value_winloss", "td_value_winloss", "td_score", "ownership",
    "scoring", "futurepos", "seki", "scoremean", "scorestdev", "lead",
    "variance_time", "shortterm_value_error", "shortterm_score_error", "scorebelief",
]


class ExportWrapper(torch.nn.Module):
    """The model plus its output postprocessing, as one ONNX-exportable module."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_spatial, input_global):
        outputs = self.model(input_spatial, input_global)
        return self.model.postprocess_output(outputs)[0]


def build_model(model_kind="b6c96-9num", pos_len=spec.POS_LEN, checkpoint=None):
    """Fresh model, or the weights from a trainer checkpoint if one is given."""
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config = dict(state["config"])
        model = Model(config, pos_len)
        model.load_state_dict(state["model"])
    else:
        config = modelconfigs.config_of_name[model_kind]
        model = Model(config, pos_len)
    return model.eval(), config


def export(model, path, opset=17):
    wrapper = ExportWrapper(model).eval()
    n = 1
    spatial = torch.zeros(n, spec.NUM_BIN_FEATURES, spec.POS_LEN, spec.POS_LEN)
    spatial[:, 0] = 1.0
    glob = torch.zeros(n, spec.NUM_GLOBAL_FEATURES)
    dynamic = {name: {0: "batch"} for name in INPUT_NAMES + OUTPUT_NAMES}
    torch.onnx.export(
        wrapper, (spatial, glob), path,
        opset_version=opset,
        input_names=INPUT_NAMES,
        output_names=OUTPUT_NAMES,
        dynamic_axes=dynamic,
        do_constant_folding=True,
        dynamo=False,
    )
    return path


def check_parity(model, path, batch=2, seed=0, atol=2e-4):
    import onnxruntime as ort

    rng = np.random.default_rng(seed)
    spatial = (rng.random((batch, spec.NUM_BIN_FEATURES, spec.POS_LEN, spec.POS_LEN)) > 0.55).astype(np.float32)
    spatial[:, 0] = 1.0
    glob = rng.standard_normal((batch, spec.NUM_GLOBAL_FEATURES)).astype(np.float32)

    with torch.no_grad():
        reference = model(torch.from_numpy(spatial), torch.from_numpy(glob))
        reference = model.postprocess_output(reference)[0]

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    got = session.run(None, {INPUT_NAMES[0]: spatial, INPUT_NAMES[1]: glob})

    worst = 0.0
    for name, ref, out in zip(OUTPUT_NAMES, reference, got):
        ref = ref.detach().numpy()
        assert ref.shape == out.shape, (name, ref.shape, out.shape)
        diff = float(np.abs(ref - out).max())
        worst = max(worst, diff)
        if diff > atol:
            raise AssertionError(f"{name}: max |pytorch - onnx| = {diff:.3e} > {atol:.1e}")
    return worst


def main(argv=None):
    parser = argparse.ArgumentParser(description="export a numerith model to ONNX")
    parser.add_argument("--model-kind", default="b6c96-9num")
    parser.add_argument("--out", required=True)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--check", action="store_true", help="compare ONNX Runtime against PyTorch")
    parser.add_argument("--checkpoint", default="", help="trainer checkpoint to export instead of a fresh model")
    args = parser.parse_args(argv)

    model, config = build_model(args.model_kind, checkpoint=args.checkpoint)
    params = sum(p.numel() for p in model.parameters())
    print(f"{args.model_kind}: {params} params, policy_len "
          f"{modelconfigs.get_policy_len(config, spec.POS_LEN)}", flush=True)
    export(model, args.out, args.opset)
    size = os.path.getsize(args.out)
    print(f"wrote {args.out} ({size / 1e6:.2f} MB)", flush=True)
    if args.check:
        worst = check_parity(model, args.out)
        print(f"parity ok, worst |pytorch - onnx| = {worst:.3e}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
