class DirectionalCorrection(nn.Module):
    """Frozen-encoder, low-rank short-to-long residual regression.

    The basis is fit on TRAINING residuals, not on test speakers. Uncertainty
    is learned per standardized coefficient; high variance shrinks a correction.
    This is a research hypothesis, not a formal guarantee of better short EER.
    """
    def __init__(self, basis, coefficient_scale):
        super().__init__()
        self.register_buffer("basis", basis.clone())
        self.register_buffer("coefficient_scale", coefficient_scale.clone())
        self.network = nn.Sequential(nn.Linear(193, HIDDEN), nn.ReLU(),
                                     nn.Linear(HIDDEN, 2 * basis.shape[1]))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def predict(self, record, seconds):
        duration = record["z"].new_full((len(record["z"]), 1), float(seconds) / 6)
        mean, log_variance = self.network(torch.cat([record["z"], duration], -1)).chunk(2, -1)
        return mean, log_variance.clamp(-6, 3)

    def delta(self, record, seconds):
        mean, log_variance = self.predict(record, seconds)
        coefficients = mean * self.coefficient_scale * torch.sigmoid(-log_variance)
        delta = coefficients @ self.basis.T
        return bounded_tangent_delta(record["z"], delta)

    def auxiliary_loss(self, record, target, seconds):
        mean, log_variance = self.predict(record, seconds)
        residual = target["identity"] - record["z"]
        coefficients = (residual @ self.basis) / self.coefficient_scale
        return gaussian_nll(coefficients, mean, log_variance).mean()


def fit_direction_basis(short_views, identity):
    # Fit only on the exact train_items manifest; never use val_pool/test_spk.
    residuals = torch.cat([identity - view["z"] for view in short_views])
    covariance = residuals.T @ residuals / max(1, len(residuals))
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance.double())
    rank = min(RESIDUAL_RANK, eigenvectors.shape[1])
    basis = eigenvectors[:, -rank:].flip(1).float()
    scale = eigenvalues[-rank:].flip(0).clamp_min(1e-6).sqrt().float()
    return basis, scale
