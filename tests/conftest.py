import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model.architecture_spec import sequential_spec  # noqa: E402
from model.graph_model import GraphModel  # noqa: E402

TINY = dict(vocab_size=256, hidden_dim=64, intermediate_dim=128, num_layers=4,
            num_heads=4, num_kv_heads=2, head_dim=16)


def tiny_spec(**kw):
    cfg = dict(TINY)
    cfg.update(kw)
    return sequential_spec(name="tiny", **cfg)


def tiny_model(seed=0, **kw):
    torch.manual_seed(seed)
    m = GraphModel(tiny_spec(**kw))
    # make every block non-trivial (random, non-zero outputs)
    for n, p in m.named_parameters():
        if p.dim() == 2:
            torch.nn.init.normal_(p, std=0.08)
        elif n.endswith("norm.weight"):
            with torch.no_grad():
                p.copy_(1 + 0.1 * torch.randn_like(p))
    return m.eval()


@pytest.fixture
def tiny():
    return tiny_model()


@pytest.fixture
def ids():
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, TINY["vocab_size"], (2, 24), generator=g)


def logits_of(spec, sd, ids):
    m = GraphModel(spec)
    m.load_state_dict(sd)
    m.eval()
    with torch.no_grad():
        return m(ids)
