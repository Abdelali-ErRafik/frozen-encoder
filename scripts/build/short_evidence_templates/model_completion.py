class PhoneticCompletion(nn.Module):
    """Predict absent broad-phone statistics and their diagonal uncertainty.

    This pilot completes projected ECAPA statistics, not raw speech. Its
    small learned head converts reliable missing statistics into a residual
    speaker-embedding correction. There is no archive or attention memory.
    """
    def __init__(self):
        super().__init__()
        self.decoder = nn.Sequential(nn.Linear(192 + G * STAT_DIM + G + 1, HIDDEN),
                                     nn.ReLU(), nn.Linear(HIDDEN, 2 * G * STAT_DIM))
        self.to_residual = nn.Linear(G * STAT_DIM, 192, bias=False)
        nn.init.zeros_(self.to_residual.weight)

    def predict(self, record, seconds, hide=None):
        observed = record["mass"] >= MIN_GROUP_MASS
        if hide is not None:
            observed = observed & ~hide
        statistics = record["stats"] * observed[..., None]
        masses = record["mass"] * observed
        duration = record["z"].new_full((len(record["z"]), 1), float(seconds) / 6)
        inputs = torch.cat([record["z"], statistics.flatten(1), masses, duration], dim=1)
        mean, log_variance = self.decoder(inputs).reshape(-1, 2, G, STAT_DIM).unbind(1)
        return mean, log_variance.clamp(-6, 3), observed

    def delta(self, record, seconds):
        mean, log_variance, observed = self.predict(record, seconds)
        confidence = torch.sigmoid(-log_variance)
        missing_statistics = (~observed)[..., None] * confidence * mean
        return bounded_tangent_delta(record["z"], self.to_residual(missing_statistics.flatten(1)))

    def auxiliary_loss(self, record, target, seconds):
        # Hide additional observed groups during TRAINING only. The actual long
        # recording supplies measurable targets for both masked and absent groups.
        hide = torch.rand_like(record["mass"]) < MASK_GROUP_PROB
        mean, log_variance, observed = self.predict(record, seconds, hide)
        target_valid = target["mass"] >= MIN_GROUP_MASS
        missing_valid = target_valid & ~observed
        nll = gaussian_nll(target["stats"], mean, log_variance).mean(-1)
        return (nll * missing_valid).sum() / missing_valid.sum().clamp_min(1)
