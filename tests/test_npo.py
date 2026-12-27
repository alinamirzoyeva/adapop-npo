"""Run with PYTHONPATH=src python -m unittest discover -s tests."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from trainer.unlearn.base import UnlearnTrainer
from trainer.unlearn.npo import NPO
from trainer.utils import compute_dpo_loss


class ToyLM(torch.nn.Module):
    """Two possible answers, each with a single supervised token."""

    def __init__(self, scores):
        super().__init__()
        self.scores = torch.nn.Parameter(torch.tensor(scores, dtype=torch.float32))

    def forward(self, input_ids, attention_mask, labels):
        scores = self.scores[input_ids[:, 0]]
        logits = torch.stack((scores, torch.zeros_like(scores)), dim=-1)
        return SimpleNamespace(
            logits=logits[:, None, :].expand(-1, 2, -1),
            loss=-F.logsigmoid(scores).mean(),
        )


def examples(indices):
    return {
        "input_ids": torch.tensor([[i, 0] for i in indices]),
        "attention_mask": torch.ones(len(indices), 2),
        "labels": torch.tensor([[-100, 0]] * len(indices)),
    }


class TestNPO(unittest.TestCase):
    def setUp(self):
        self.model = ToyLM([-2, -2, 0])
        self.ref = ToyLM([0, 0, 0])
        self.batch = {"forget": examples([0, 1]), "retain": examples([2])}

    def trainer(self, beta):
        # Skip Hugging Face setup and device placement, keep the real loss paths.
        with (
            patch.object(UnlearnTrainer, "__init__", return_value=None),
            patch.object(NPO, "model", self.model, create=True),
            patch.object(NPO, "_prepare_ref_model", return_value=self.ref),
        ):
            return NPO(beta=beta)

    def test_per_answer_loss_and_gradient(self):
        self.batch["forget"]["pop_sum"] = torch.tensor([100.0, 3000.0])
        loss = self.trainer("adapop").compute_loss(self.model, self.batch)
        beta = torch.tensor([58.7 * s ** (-0.796) for s in (100, 3000)])
        p = torch.sigmoid(torch.tensor(-2.0))
        ratio = p / 0.5
        expected = (2 / beta * torch.log1p(ratio**beta)).mean() + math.log(2)
        torch.testing.assert_close(loss, expected)

        loss.backward()
        weights = 2 * ratio**beta / (1 + ratio**beta)
        torch.testing.assert_close(self.model.scores.grad[:2], weights * (1 - p) / 2)
        self.assertAlmostEqual(self.model.scores.grad[2].item(), -0.5)
        self.assertIsNone(self.ref.scores.grad)

    def test_initial_gradient_matches_classic_npo(self):
        self.model = ToyLM([0, 0, 0])
        self.batch["forget"] = examples([0])
        self.batch["forget"]["pop_sum"] = torch.tensor([100.0])
        for beta in ("adapop", 0.1):
            loss = self.trainer(beta).compute_loss(self.model, self.batch)
            (grad,) = torch.autograd.grad(loss, self.model.scores)
            torch.testing.assert_close(grad, torch.tensor([0.5, 0.0, -0.5]))

    def test_classic_npo_without_popularity(self):
        loss = self.trainer(0.1).compute_loss(self.model, self.batch)
        log_ratio = F.logsigmoid(torch.tensor(-2.0)) + math.log(2)
        expected = -20 * F.logsigmoid(-0.1 * log_ratio) + math.log(2)
        torch.testing.assert_close(loss, expected)

    def test_clipping_and_missing_popularity(self):
        trainer = self.trainer("adapop")
        with self.assertRaisesRegex(ValueError, "pop_sum"):
            trainer.compute_loss(self.model, self.batch)
        self.batch["forget"]["pop_sum"] = torch.tensor([0.0, 1e6])
        beta = trainer._forget_beta(self.batch["forget"])
        torch.testing.assert_close(beta, torch.tensor([2.0, 0.05]))

    def test_no_accidental_broadcasting(self):
        with self.assertRaisesRegex(ValueError, "one beta"):
            compute_dpo_loss(
                self.model,
                self.ref,
                lose_inputs=self.batch["forget"],
                beta=torch.ones(2, 1),
            )
