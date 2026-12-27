import logging
import math

from trainer.unlearn.grad_diff import GradDiff
from trainer.utils import beta_from_pop_sum_tensor, compute_dpo_loss

logger = logging.getLogger(__name__)


class NPO(GradDiff):
    def __init__(self, beta=1.0, *args, beta_a=58.7, beta_b=0.796, **kwargs):
        if beta == "adapop":
            if not all(math.isfinite(x) and x > 0 for x in (beta_a, beta_b)):
                raise ValueError("AdaPop beta_a and beta_b must be finite and positive")
        elif not isinstance(beta, (int, float)) or not math.isfinite(beta) or beta <= 0:
            raise ValueError("NPO beta must be a positive number or 'adapop'")
        super().__init__(*args, **kwargs)
        self.beta = beta
        self.beta_a = beta_a
        self.beta_b = beta_b
        self._logged_beta = False
        if self.ref_model is None:
            self.ref_model = self._prepare_ref_model(self.model)

    def _forget_beta(self, forget_inputs):
        if self.beta != "adapop":
            return self.beta

        if "pop_sum" not in forget_inputs:
            raise ValueError(
                "NPO with beta=adapop requires pop_sum for each forget example"
            )
        scores = forget_inputs["pop_sum"].detach().float().reshape(-1)
        if scores.numel() != forget_inputs["labels"].shape[0]:
            raise ValueError("Expected one pop_sum per forget example")
        beta = beta_from_pop_sum_tensor(scores, beta_a=self.beta_a, beta_b=self.beta_b)
        if not self._logged_beta:
            logger.info(
                "NPO beta=adapop, first forget example: pop_sum=%g, beta=%g",
                scores[0].item(),
                beta[0].item(),
            )
            self._logged_beta = True
        return beta

    def compute_loss(self, model, inputs, return_outputs=False):
        forget_inputs = inputs["forget"]

        forget_loss, forget_outputs = compute_dpo_loss(
            model=model,
            ref_model=self.ref_model,
            win_inputs=None,
            lose_inputs=forget_inputs,
            beta=self._forget_beta(forget_inputs),
        )

        retain_inputs = inputs["retain"]
        retain_inputs = {
            "input_ids": retain_inputs["input_ids"],
            "attention_mask": retain_inputs["attention_mask"],
            "labels": retain_inputs["labels"],
        }
        retain_loss = self.compute_retain_loss(model=model, retain_inputs=retain_inputs)

        loss = self.gamma * forget_loss + self.alpha * retain_loss
        return (loss, forget_outputs) if return_outputs else loss
