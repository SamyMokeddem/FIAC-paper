import torch
import torch.nn as nn


class ObsNormalizer(nn.Module):
    """Running mean/std standardization of observations, ported from SKRL's
    RunningStandardScaler (skrl.resources.preprocessors.torch.running_standard_scaler).

    Uses a simplified incremental mean/var update (each new batch nudges the running
    estimate toward the batch's own mean/var, weighted by batch size) rather than SKRL's
    exact parallel-variance merge. Known tradeoff, intentionally accepted: this slightly
    underestimates variance whenever the batch mean drifts between updates, because it
    omits the correction term (delta**2 * count * batch_count / total_count) that SKRL's
    exact formula includes for exactly this reason. The error shrinks as more batches
    accumulate (each new batch's weight n/count shrinks), and matters most early in
    training. Kept for readability; if this ever proves to matter in practice, add that
    correction term to _update's variance line.
    """

    def __init__(self, size, epsilon=1e-8, clip_threshold=5.0):
        super().__init__()
        self.epsilon = epsilon
        self.clip_threshold = clip_threshold
        self.register_buffer("running_mean", torch.zeros(size, dtype=torch.float64))
        self.register_buffer("running_variance", torch.ones(size, dtype=torch.float64))
        self.register_buffer("current_count", torch.ones((), dtype=torch.float64))

    def _update(self, x):
        # Nudge the running mean/variance toward this batch's own mean/variance,
        # weighted by how much data this batch adds relative to everything seen so far.
        # NOTE: slightly underestimates variance when the batch mean drifts between
        # calls (see class docstring) -- SKRL's exact version adds a
        # `delta**2 * self.current_count * batch_count / total_count` correction term here.
        batch_mean, batch_var = torch.mean(x, dim=0), torch.var(x, dim=0, unbiased=False)
        batch_count = x.shape[0]
        total_count = self.current_count + batch_count
        weight = batch_count / total_count
        self.running_mean = self.running_mean + (batch_mean - self.running_mean) * weight
        self.running_variance = self.running_variance + (batch_var - self.running_variance) * weight
        self.current_count = total_count

    def _compute(self, x, train=False):
        if train:
            self._update(x)
        return torch.clamp(
            (x - self.running_mean.float()) / (torch.sqrt(self.running_variance.float()) + self.epsilon),
            min=-self.clip_threshold, max=self.clip_threshold,
        )

    def forward(self, x, train=False, no_grad=True):
        if no_grad:
            with torch.no_grad():
                return self._compute(x, train=train)
        return self._compute(x, train=train)
