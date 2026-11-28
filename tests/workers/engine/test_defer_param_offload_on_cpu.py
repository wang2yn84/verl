# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for deferred actor parameter offload between old_log_prob and update_actor."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from verl.workers.engine.base import BaseEngineCtx


class _DummyEngine:
    """Minimal stand-in for BaseEngine recording all engine.to() calls."""

    def __init__(self, param_offload: bool = True, optimizer_offload: bool = True):
        self.is_param_offload_enabled = param_offload
        self.is_optimizer_offload_enabled = optimizer_offload
        self.mode = None
        self.to_calls: list[tuple[str, bool, bool, bool]] = []

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        self.to_calls.append((device, model, optimizer, grad))


def test_eval_ctx_default_offloads_on_exit():
    engine = _DummyEngine(param_offload=True, optimizer_offload=True)
    with patch("verl.workers.engine.base.get_device_name", return_value="cuda"):
        with BaseEngineCtx(engine, mode="eval"):
            assert engine.mode == "eval"
            assert engine.to_calls == [("cuda", True, False, False)]
    assert engine.mode is None
    assert engine.to_calls == [
        ("cuda", True, False, False),
        ("cpu", True, False, False),
    ]


def test_eval_ctx_defer_offload_keeps_params_resident_until_train_exit():
    engine = _DummyEngine(param_offload=True, optimizer_offload=True)
    with patch("verl.workers.engine.base.get_device_name", return_value="cuda"):
        with BaseEngineCtx(engine, mode="eval", offload_on_exit=False):
            assert engine.mode == "eval"
        # Params remain on device after eval_mode exits normally.
        assert engine.mode is None
        assert engine.to_calls == [("cuda", True, False, False)]

        # Subsequent train_mode loads optimizer/grad and offloads everything on exit.
        with BaseEngineCtx(engine, mode="train"):
            assert engine.mode == "train"
        assert engine.mode is None

    assert engine.to_calls == [
        ("cuda", True, False, False),
        ("cuda", True, True, True),
        ("cpu", True, True, True),
    ]


def test_eval_ctx_offloads_on_exception_even_when_deferred():
    engine = _DummyEngine(param_offload=True, optimizer_offload=True)
    with patch("verl.workers.engine.base.get_device_name", return_value="cuda"):
        with pytest.raises(RuntimeError, match="boom"):
            with BaseEngineCtx(engine, mode="eval", offload_on_exit=False):
                raise RuntimeError("boom")
    assert engine.mode is None
    assert engine.to_calls == [
        ("cuda", True, False, False),
        ("cpu", True, False, False),
    ]


def test_disable_auto_offload_skips_both_enter_and_exit():
    engine = _DummyEngine(param_offload=True, optimizer_offload=True)
    with patch("verl.workers.engine.base.get_device_name", return_value="cuda"):
        with BaseEngineCtx(engine, mode="eval", disable_auto_offload=True, offload_on_exit=False):
            pass
    assert engine.to_calls == []


class _DictLike(dict):
    def __getattr__(self, key):
        return self[key]


def _make_trainer_stub(
    *,
    defer_param_offload: bool = True,
    critic_warmup: int = 0,
    global_steps: int = 1,
    use_critic: bool = False,
    use_reference_policy: bool = False,
    ref_in_actor: bool = False,
):
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    stub = SimpleNamespace(
        config=_DictLike(
            actor_rollout_ref=_DictLike(
                actor=_DictLike(defer_param_offload=defer_param_offload),
            ),
            trainer=_DictLike(critic_warmup=critic_warmup),
        ),
        global_steps=global_steps,
        use_critic=use_critic,
        use_reference_policy=use_reference_policy,
        ref_in_actor=ref_in_actor,
    )
    return PPOTrainer._should_defer_actor_param_offload(stub)


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        (dict(defer_param_offload=False), False),
        (dict(defer_param_offload=True), True),
        (dict(defer_param_offload=True, use_reference_policy=True, ref_in_actor=True), True),
        (dict(defer_param_offload=True, use_reference_policy=True, ref_in_actor=False), False),
        (dict(defer_param_offload=True, use_critic=True), False),
        (dict(defer_param_offload=True, critic_warmup=5, global_steps=2), False),
        (dict(defer_param_offload=True, critic_warmup=5, global_steps=5), True),
    ],
)
def test_should_defer_actor_param_offload_matrix(kwargs, expected):
    assert _make_trainer_stub(**kwargs) is expected
