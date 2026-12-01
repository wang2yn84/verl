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
"""Unit tests verifying FSDPEngine.get_per_tensor_param casts FP32 masters to BF16 before rollout quantization."""

import ast
import unittest

import torch


def _extract_get_per_tensor_param():
    """Load FSDPEngine.get_per_tensor_param from source without GPU/Ray imports."""
    path = "verl/workers/engine/fsdp/transformer_impl.py"
    with open(path, encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src, filename=path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "FSDPEngine":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "get_per_tensor_param":
                    mod = ast.Module(body=[item], type_ignores=[])
                    ns = {"torch": torch}
                    exec(compile(mod, path, "exec"), ns)
                    return ns["get_per_tensor_param"]
    raise AssertionError("FSDPEngine.get_per_tensor_param not found")


class _FakeFSDPEngine:
    def __init__(self, params, peft_config=None, quantizer=None):
        self._params = params
        self._peft_config = peft_config
        self._rollout_weight_quantizer = quantizer

    def _get_per_tensor_param(self, layered_summon=False, base_sync_done=False, **kwargs):
        return iter(self._params), self._peft_config


class TestFSDPRolloutQuantizerBf16Cast(unittest.TestCase):
    def test_fp32_master_weights_cast_to_bf16_before_quantizer(self):
        get_per_tensor_param = _extract_get_per_tensor_param()
        seen = {}

        def fake_quantizer(param_iter):
            for name, tensor in param_iter:
                seen[name] = tensor.dtype
                yield name, tensor

        engine = _FakeFSDPEngine(
            params=[
                ("model.layers.0.mlp.gate_proj.weight", torch.randn(4, 4, dtype=torch.float32)),
                ("model.layers.0.int_buf", torch.arange(4, dtype=torch.int64)),
            ],
            quantizer=fake_quantizer,
        )
        out_iter, peft_cfg = get_per_tensor_param(engine)
        out = dict(out_iter)
        self.assertIsNone(peft_cfg)
        self.assertEqual(seen["model.layers.0.mlp.gate_proj.weight"], torch.bfloat16)
        self.assertEqual(out["model.layers.0.mlp.gate_proj.weight"].dtype, torch.bfloat16)
        self.assertEqual(seen["model.layers.0.int_buf"], torch.int64)

    def test_no_quantizer_keeps_original_dtype(self):
        get_per_tensor_param = _extract_get_per_tensor_param()
        engine = _FakeFSDPEngine(
            params=[("w", torch.randn(2, 2, dtype=torch.float32))],
            quantizer=None,
        )
        out_iter, _ = get_per_tensor_param(engine)
        out = dict(out_iter)
        self.assertEqual(out["w"].dtype, torch.float32)

    def test_peft_with_quantizer_raises(self):
        get_per_tensor_param = _extract_get_per_tensor_param()
        engine = _FakeFSDPEngine(
            params=[("w", torch.randn(2, 2, dtype=torch.float32))],
            peft_config={"r": 8},
            quantizer=lambda it: it,
        )
        with self.assertRaises(NotImplementedError):
            get_per_tensor_param(engine)


if __name__ == "__main__":
    unittest.main()
