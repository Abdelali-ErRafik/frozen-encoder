class ReconstructionEvidence(nn.Module):
    """Phone-group-conditioned statistics decoder under an identity hypothesis.

    The output index is the phonetic group; no waveform or identity label is
    synthesized at inference. A zero identity vector trains a population model.
    Scoring compares conditional and population likelihoods of OBSERVED data.
    """
    def __init__(self):
        super().__init__()
        self.decoder = nn.Sequential(nn.Linear(192, HIDDEN), nn.ReLU(),
                                     nn.Linear(HIDDEN, 2 * G * STAT_DIM))
        self.register_buffer("score_scale", torch.tensor(1.0))

    def predict(self, identity):
        mean, log_variance = self.decoder(identity).reshape(-1, 2, G, STAT_DIM).unbind(1)
        return mean, log_variance.clamp(-6, 3)

    def nll(self, identity, observed):
        mean, log_variance = self.predict(identity)
        error = gaussian_nll(observed["stats"], mean, log_variance).mean(-1)
        weights = observed["mass"] * (observed["mass"] >= MIN_GROUP_MASS)
        return (error * weights).sum(-1) / weights.sum(-1).clamp_min(1e-6)

    def training_loss(self, observed, positive_identity, negative_identity):
        positive = self.nll(positive_identity, observed)
        negative = self.nll(negative_identity, observed)
        population = self.nll(torch.zeros_like(positive_identity), observed)
        # Same-speaker identity comes from a DIFFERENT training utterance.
        # Negative identity always comes from a DIFFERENT training speaker.
        contrast = F.softplus((positive - negative + 0.1) * 5) / 5
        return positive.mean() + 0.25 * population.mean() + contrast.mean()

    def directional_evidence(self, source, destination):
        conditioned = self.nll(source["z"], destination)
        population = self.nll(torch.zeros_like(source["z"]), destination)
        return population - conditioned


def reconstruction_scores(module, left, right, left_seconds, right_seconds, strength=1.0):
    baseline = (left["z"] * right["z"]).sum(-1)
    if min(left_seconds, right_seconds) >= PROTECT_FROM_SECONDS or strength == 0:
        return baseline
    evidence = 0.5 * (module.directional_evidence(left, right)
                      + module.directional_evidence(right, left))
    reliability = max(duration_weight(left_seconds), duration_weight(right_seconds))
    correction = torch.tanh(evidence / module.score_scale.clamp_min(0.05))
    return baseline + strength * reliability * RECON_SCORE_WEIGHT * correction
