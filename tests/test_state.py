from __future__ import annotations

import torch
from torch import nn

from recomputeguard.state import (
    capture_python_state,
    python_state_diff,
    rng_digest,
    rng_state,
    snapshot_buffers,
)


class CounterModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.events: list[int] = []
        self.counts: dict[str, int] = {"n": 0}
        self._tensor_attr = torch.zeros(2)


def test_capture_python_state_detects_integer_counter_mutation() -> None:
    module = CounterModule()
    before = capture_python_state(module)
    module.calls += 1
    after = capture_python_state(module)
    diff = python_state_diff(before, after)
    assert "calls" in diff
    assert diff["calls"]["ordinary"] == "0"
    assert diff["calls"]["checkpointed"] == "1"


def test_capture_python_state_detects_container_mutation() -> None:
    module = CounterModule()
    before = capture_python_state(module)
    module.events.append(3)
    module.counts["n"] += 1
    after = capture_python_state(module)
    diff = python_state_diff(before, after)
    assert "events" in diff
    assert "counts" in diff


def test_capture_python_state_ignores_tensor_attributes() -> None:
    module = CounterModule()
    before = capture_python_state(module)
    module._tensor_attr.add_(5.0)
    after = capture_python_state(module)
    assert before == after


def test_capture_python_state_sees_readonly_nested_attributes() -> None:
    module = CounterModule()
    state = capture_python_state(module)
    assert state["calls"] == 0
    assert state["events"] == []
    assert state["counts"] == {"n": 0}


def test_snapshot_buffers_clones_values() -> None:
    module = nn.Module()
    module.register_buffer("acc", torch.tensor([1.0, 2.0], dtype=torch.float64))
    before = snapshot_buffers(module)
    module.acc.add_(1.0)
    after = snapshot_buffers(module)
    assert torch.equal(before["acc"], torch.tensor([1.0, 2.0], dtype=torch.float64))
    assert torch.equal(after["acc"], torch.tensor([2.0, 3.0], dtype=torch.float64))


def test_rng_digest_changes_after_random_draw() -> None:
    torch.manual_seed(123)
    before = rng_state()
    digest_before = rng_digest(before)
    torch.rand(4)
    after = rng_state()
    digest_after = rng_digest(after)
    assert digest_before != digest_after
    assert len(digest_before or "") == 64
