from setup_run import np
import boosted
from common import rng_for, radius
from sklearn.model_selection import KFold
from scipy.special import ndtr


def hetero(rep):
    generator = rng_for("v5_hetero", rep)
    features = generator.normal(size=(600, 5))
    noise = generator.normal(size=600)
    # Share the same test covariates across all noise contrasts within a repetition.
    test = generator.normal(size=(2000, 5))
    group = test[:, 1] > 0
    fit = 300
    rows = []
    for contrast in (1, 2, 4):
        low = np.sqrt(2 / (1 + contrast**2))
        sd = low * np.where(features[:, 1] > 0, contrast, 1)
        residual = features[:, 0] + sd * noise
        beta = np.linalg.lstsq(features[:fit], residual[:fit], rcond=None)[0]
        adjustment = features[fit:] @ beta
        observed = residual[fit:]
        losses = []
        for train, valid in KFold(3, shuffle=True, random_state=rep + 76).split(features[:fit]):
            indices = np.r_[train, valid]
            losses.append(
                boosted.train(features[indices], residual[indices], len(train), 500, True)[2]
            )
        rounds = int(np.argmin(np.mean(losses, axis=0)))
        sigma = low * np.where(group, contrast, 1)
        center, scale, _ = boosted.train(np.vstack([features, test]), residual[:fit], fit, rounds)
        half = radius(abs(observed - center[fit:600]) / scale[fit:600]) * scale[600:]
        score = abs(observed - adjustment)
        for name, location, width in [
            ("Vanilla", 0, radius(abs(residual))),
            ("ACP", test @ beta, radius(score)),
            ("ScaleOracle", test @ beta, radius(score / sd[fit:]) * sigma),
            ("Boost", center[600:], half),
        ]:
            shift = location - test[:, 0]
            coverage = ndtr((shift + width) / sigma) - ndtr((shift - width) / sigma)
            rows.append(
                dict(
                    rep=rep,
                    contrast=contrast,
                    method=name,
                    length=2 * np.mean(width),
                    cov=coverage.mean(),
                    low=coverage[~group].mean(),
                    high=coverage[group].mean(),
                    rounds=rounds,
                )
            )
    return rows
