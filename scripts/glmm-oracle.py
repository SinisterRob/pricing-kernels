"""Regenerate the Poisson GLMM fixtures with a dense independent solver."""
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize_scalar, root
from scipy.special import gammaln


def reference(counts, ids, weights, offsets, x):
    # Solve all fixed and random scores simultaneously by MINPACK. The
    # documented approximation profiles joint modes, not integrated MLEs.
    y, w, o = map(np.asarray, (counts, weights, offsets))
    z = np.eye(max(ids) + 1)[ids]
    design = np.column_stack((np.ones(len(y)), x, z))
    initial = np.zeros(design.shape[1])
    initial[0] = np.log((w @ y) / (w @ np.exp(o)))

    def profile(log_variance):
        variance = np.exp(log_variance)
        penalty = np.r_[0., 0., np.ones(z.shape[1]) / variance]

        def score(theta):
            mu = np.exp(design @ theta + o)
            return design.T @ (w * (y - mu)) - penalty * theta

        solution = root(score, initial, method="lm", options={"xtol": 1e-13})
        assert solution.success and np.max(np.abs(score(solution.x))) < 1e-8
        eta = design @ solution.x + o
        mu = np.exp(eta)
        u = solution.x[2:]
        info = z.T @ ((w * mu)[:, None] * z)
        sign, logdet = np.linalg.slogdet(np.eye(len(u)) + variance * info)
        assert sign == 1
        ll = w @ (y * eta - mu - gammaln(y + 1)) - (u @ u / variance + logdet) / 2
        return dict(ll=ll, variance=variance, beta=solution.x[:2].tolist(), u=u.tolist(),
                    credibility=(1 - 1 / (1 + variance * info.diagonal())).tolist())

    bounds = np.log([1e-8, 1e4])
    result = minimize_scalar(lambda s: -profile(s)["ll"], bounds=bounds,
                             method="bounded", options={"xatol": 1e-10})
    assert result.success
    best = max(map(profile, [*bounds, result.x]), key=lambda r: r["ll"])
    return dict(y=counts, ids=ids, weights=weights, offsets=offsets, x=x,
                lower=bool(best["variance"] <= 1.000001e-8), **best)


if __name__ == "__main__":
    cases = [
        reference([0, 1, 0, 2, 2, 1, 4, 2, 7, 3, 6, 10, 12, 16, 8, 13],
                  [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4],
                  [1., 2., 0.5, 1.] * 4, [0.1, -0.2, 0., 0.25] * 4,
                  [-1., 1., 0., 0.5] * 4),
        reference([1, 2, 3] * 4, [i // 3 for i in range(12)], [1.] * 12,
                  [0.] * 12, [-1., 0., 1.] * 4),
    ]
    path = Path(__file__).resolve().parents[1] / "tests/fixtures/glmm.json"
    path.write_text(json.dumps(dict(scipy=scipy.__version__, cases=cases),
                               indent=2, allow_nan=False) + "\n")
