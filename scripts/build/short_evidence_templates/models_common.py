def bounded_tangent_delta(z, delta):
    # A bounded rotation, rather than an uncontrolled increase in vector norm.
    delta = delta - (delta * z).sum(-1, keepdim=True) * z
    norm = delta.norm(dim=-1, keepdim=True).clamp_min(MAX_CORRECTION_NORM)
    return delta * (MAX_CORRECTION_NORM / norm)


def gaussian_nll(target, mean, log_variance):
    return 0.5 * (log_variance + (target - mean).square() * (-log_variance).exp())


def corrected_embeddings(module, record, seconds, strength=1.0):
    z = record["z"]
    if seconds >= PROTECT_FROM_SECONDS or strength == 0:
        # EXACT bypass: no extra normalization and no call into the new module.
        return z
    delta = module.delta(record, seconds)
    return F.normalize(z + strength * duration_weight(seconds) * delta, dim=-1)
