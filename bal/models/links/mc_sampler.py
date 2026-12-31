import warnings
from functools import partial
from itertools import chain

import torch
import torch.nn as nn

from .classifier import get_values


class MCSampler(nn.Module):
    """Monte Carlo Dropout wrapper using online Welford statistics.

    Tracks running mean and variance across T stochastic forward passes so
    peak memory stays O(1) in mc_iteration instead of stacking all T outputs.
    """

    def __init__(
        self,
        predictor,
        mc_iteration,
        activation=partial(torch.softmax, dim=1),
        reduce_mean=partial(torch.argmax, dim=1),
        reduce_var=partial(torch.mean, dim=1),
        mode="variance",
        eps=1e-8,
        x_keys=0,
        return_all_latent=False,
    ):
        super().__init__()
        if not callable(predictor):
            raise TypeError("predictor must be callable.")
        if mode not in ("variance", "entropy"):
            raise NotImplementedError(f"Unsupported mode: {mode}")

        self.add_module("predictor", predictor)
        self.activation = activation
        self.mc_iteration = mc_iteration
        self.reduce_mean = reduce_mean
        self.reduce_var = reduce_var
        self.mode = mode
        self.eps = eps
        self.return_all_latent = return_all_latent
        self.x_keys = x_keys

    @staticmethod
    def _finalize(mean, m2, count, mode="variance", reduce_mean=None, reduce_var=None, eps=1e-8):
        if mode == "variance":
            var = m2 / (count - 1) if count > 1 else torch.zeros_like(mean)
        elif mode == "entropy":
            var = -mean * torch.log2(mean + eps)
        else:
            raise NotImplementedError(f"Unsupported mode: {mode}")

        if reduce_mean is not None:
            mean = reduce_mean(mean)
        if reduce_var is not None:
            var = reduce_var(var)
        return mean, var

    def _apply_activation(self, logits):
        if self.activation is None:
            return logits
        if isinstance(logits, (list, tuple)):
            return [act(out) for act, out in zip(self.activation, logits)]
        return self.activation(logits)

    def forward(self, *args, **kwargs):
        if self.training:
            warnings.warn("MC sampling is skipped while the module is in training mode.")
            return self.predictor(*args, **kwargs)

        x = get_values(args, kwargs, self.x_keys)
        stored_activations = None
        is_multi = False
        means = None
        m2s = None

        for step in range(1, self.mc_iteration + 1):
            if self.return_all_latent:
                logits, stored_activations = self.predictor(x)
            else:
                logits = self.predictor(x)

            y = self._apply_activation(logits)
            if step == 1:
                is_multi = isinstance(y, (list, tuple))
                if is_multi:
                    means = [t.clone() for t in y]
                    m2s = [torch.zeros_like(t) for t in y]
                else:
                    means = y.clone()
                    m2s = torch.zeros_like(y)
            else:
                # Welford online update for unbiased sample variance.
                if is_multi:
                    for idx, t in enumerate(y):
                        delta = t - means[idx]
                        means[idx] = means[idx] + delta / step
                        m2s[idx] = m2s[idx] + delta * (t - means[idx])
                else:
                    delta = y - means
                    means = means + delta / step
                    m2s = m2s + delta * (y - means)

        if is_multi:
            r_means = [None] * len(means) if self.reduce_mean is None else self.reduce_mean
            r_vars = [None] * len(means) if self.reduce_var is None else self.reduce_var
            outputs = [
                self._finalize(m, s, self.mc_iteration, self.mode, rm, rv, self.eps)
                for m, s, rm, rv in zip(means, m2s, r_means, r_vars)
            ]
            ret = list(chain.from_iterable(outputs))
        else:
            ret = self._finalize(
                means,
                m2s,
                self.mc_iteration,
                self.mode,
                self.reduce_mean,
                self.reduce_var,
                self.eps,
            )

        if self.return_all_latent:
            return ret, stored_activations
        return ret
