"""`--export-best` 必须导"最好的那一轮"，不是最后一轮。

热启动微调的 val_loss 几乎总是在前一两轮到底，之后是背语料。默认导出最后
一个 epoch，等于每代都把比父代更差的模型交给下一代。这里钉两件事：
.best 里的权重真的被取回来；没有 .best 时什么都不改、也不会炸。
"""

import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import arch_nbtft  # noqa: E402
from train_resnet import load_best_weights  # noqa: E402


def _model(seed=7):
    torch.manual_seed(seed)
    return arch_nbtft.NbtftNet(
        channels=32, mid=32, trunk=["nbt", "tf", "nbt"], heads=2
    )


def _checkpoint(model, val_loss):
    return {"model": model.state_dict(), "history": [{"epoch": 1, "val_loss": val_loss}]}


def test_best_weights_are_restored(tmp_path):
    live = _model()
    best = _model(seed=99)
    last = _model(seed=1234)
    # 三套权重必须真的不同，否则"什么都没做"也能过这个测试。
    for other in (best, last):
        assert max(
            float((live.state_dict()[k] - other.state_dict()[k]).abs().max())
            for k in live.state_dict()
        ) > 0

    path = tmp_path / "candidate.pt"
    torch.save(_checkpoint(last, 2.9), path)                      # 最后一轮：较差
    torch.save(_checkpoint(best, 2.5), pathlib.Path(str(path) + ".best"))  # 最好的一轮

    ok, val = load_best_weights(live, path, "cpu")
    assert ok and abs(val - 2.5) < 1e-6
    for key, tensor in best.state_dict().items():
        assert torch.equal(live.state_dict()[key], tensor), key


def test_missing_best_leaves_the_model_alone(tmp_path):
    live = _model()
    before = {k: v.detach().clone() for k, v in live.state_dict().items()}
    path = tmp_path / "candidate.pt"
    torch.save(_checkpoint(_model(seed=99), 9.9), path)  # 只有最后一轮，没有 .best

    ok, val = load_best_weights(live, path, "cpu")
    assert not ok and val != val  # nan
    for key, tensor in before.items():
        assert torch.equal(live.state_dict()[key], tensor), key
