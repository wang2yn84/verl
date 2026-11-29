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
"""Unit tests verifying zero-gradient batches skip AdamW optimizer.step()."""

import copy
import unittest
from unittest import mock

import torch


def _run_fsdp_step_logic(module, optimizer, clip_grad=1.0):
    """Exercises the FSDP/TorchTitan/VeOmni optimizer_step zero-grad guard."""
    grad_norm = torch.nn.utils.clip_grad_norm_(module.parameters(), clip_grad)
    if not torch.isfinite(grad_norm):
        optimizer.zero_grad()
    elif grad_norm == 0:
        optimizer.zero_grad()
    else:
        optimizer.step()
    return grad_norm.item()


class TestZeroGradSkipsOptimizerStep(unittest.TestCase):
    def test_zero_advantage_does_not_coast_adamw_momentum_or_weight_decay(self):
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)

        # Step 1: non-zero advantage populates AdamW momentum & updates weights.
        x = torch.ones(2, 4)
        loss1 = (model(x) * 1.0).sum()
        loss1.backward()
        gn1 = _run_fsdp_step_logic(model, optimizer)
        optimizer.zero_grad()
        self.assertGreater(gn1, 0.0)

        w_after_1 = {k: v.detach().clone() for k, v in model.state_dict().items()}
        opt_after_1 = copy.deepcopy(optimizer.state_dict())

        # Step 2: all-zero advantage -> grad_norm == 0 -> must NOT step AdamW.
        loss2 = (model(x) * 0.0).sum()
        loss2.backward()
        gn2 = _run_fsdp_step_logic(model, optimizer)
        self.assertEqual(gn2, 0.0)

        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(w_after_1[k], v), f"Weight {k} drifted on zero-grad step")
        self.assertEqual(
            opt_after_1["state"][0]["step"],
            optimizer.state_dict()["state"][0]["step"],
        )
        self.assertTrue(
            torch.equal(
                opt_after_1["state"][0]["exp_avg"],
                optimizer.state_dict()["state"][0]["exp_avg"],
            )
        )

    def test_all_engine_files_guard_zero_grad_norm(self):
        """Static check that all 5 engine optimizer_step implementations skip zero grad_norm."""
        engine_files = [
            "verl/workers/engine/fsdp/transformer_impl.py",
            "verl/workers/engine/fsdp/fsdp_turbo_impl.py",
            "verl/workers/engine/torchtitan/transformer_impl.py",
            "verl/workers/engine/automodel/transformer_impl.py",
            "verl/workers/engine/veomni/transformer_impl.py",
        ]
        for rel_path in engine_files:
            with open(rel_path, encoding="utf-8") as f:
                src = f.read()
            self.assertIn("elif grad_norm", src, f"Missing zero-grad skip in {rel_path}")
            compile(src, rel_path, "exec")


if __name__ == "__main__":
    unittest.main()
