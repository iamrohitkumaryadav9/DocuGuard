from pathlib import Path

import numpy as np
import pytest
import torch

from docuguard.nets import TamperNet
from docuguard.pipeline import MODELS

WEIGHTS = sorted(Path(MODELS).glob("tamper_seed*.pt"))


@pytest.mark.parametrize("path", WEIGHTS, ids=lambda p: p.stem)
def test_16_bit_training_and_32_bit_use_agree(path, make_card):
    """Found during development: rounded filter weights made the deployed model much weaker than the trained one."""
    net = TamperNet()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval()
    assert torch.equal(net.srm, TamperNet().srm), "weights were saved with a different filter"
    img = make_card(0)[1]
    tiles = np.stack([img[y:y + 64, x:x + 224] for y in range(200, 700, 64) for x in range(150, 900, 150)])
    x = torch.from_numpy(tiles.transpose(0, 3, 1, 2).copy())
    with torch.inference_mode():
        full = net(x)[0].numpy()
        with torch.autocast("cpu", torch.bfloat16):
            half = net(x)[0].float().numpy()
    assert np.corrcoef(full, half)[0, 1] > .995
