"""Train around a rolling positive-score quantile with projected dual ascent."""

import math

import torch


class PrimalDualLoss:
    def __init__(self, target, *, tau=0.25, dual_lr=0.1, margin=0.0, beta=0.01,
                 regularizer="quantile_gap", bank_size=512):
        if not 0 < target < 1 or not 0 <= margin < target:
            raise ValueError("require 0 < target < 1 and 0 <= margin < target")
        if tau <= 0 or dual_lr <= 0 or beta < 0 or bank_size < 1:
            raise ValueError("require positive tau, dual_lr and bank_size, and nonnegative beta")
        if regularizer not in {"quantile_gap", "cvar", "none"}:
            raise ValueError(f"unknown regularizer: {regularizer!r}")
        self.target, self.tau, self.dual_lr, self.margin = target, tau, dual_lr, margin
        self.beta, self.regularizer, self.bank_size = beta, regularizer, bank_size
        self.bank = None
        self.multiplier = 0.0

    def _soft_quantile(self, positive, reference):
        # Keep the empirical quantile as the forward value. In the backward pass,
        # distribute its gradient among current samples near that quantile.
        weights = torch.softmax(-(positive.detach() - reference).abs() / self.tau, dim=0)
        local = (weights * positive).sum()
        return reference + (local - local.detach())

    def __call__(self, logits, labels):
        positive, negative = logits[labels == 1], logits[labels == 0]
        if positive.numel():
            recent = positive.detach() if self.bank is None else torch.cat((self.bank, positive.detach()))
            self.bank = recent[-self.bank_size:].clone()
        if self.bank is None or not positive.numel() or not negative.numel():
            # A batch with one missing class cannot estimate both rates.
            return torch.nn.functional.binary_cross_entropy_with_logits(logits, labels), None

        rank = math.ceil(self.target * self.bank.numel())
        # Sort the small bank for backend portability. The selected score is detached.
        threshold = self.bank.sort().values[rank - 1]
        fnr = torch.sigmoid((threshold - positive) / self.tau).mean()
        fpr = torch.sigmoid((negative - threshold) / self.tau).mean()
        constraint = fnr - self.target + self.margin
        penalty = logits.new_zeros(())
        if self.beta and self.regularizer == "quantile_gap":
            center = self._soft_quantile(positive, self.bank.median())
            tail = self._soft_quantile(positive, threshold)
            penalty = center - tail
        elif self.beta and self.regularizer == "cvar":
            # Lower-tail expected shortfall at the rolling quantile cutoff.
            penalty = (threshold - positive).relu().mean() / self.target

        loss = fpr + self.multiplier * constraint + self.beta * penalty
        return loss, {"fnr": fnr.detach(), "fpr": fpr.detach(), "threshold": threshold}

    def update_dual(self, stats):
        values = {name: float(value) for name, value in stats.items()}
        violation = values["fnr"] - self.target + self.margin
        self.multiplier = max(0.0, self.multiplier + self.dual_lr * violation)
        values["lambda"] = self.multiplier
        return values
