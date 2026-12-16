"""Regenerate independent model references. Run with OPENBLAS_NUM_THREADS=1."""
import json
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

import numpy as np
import statsmodels
import statsmodels.api as sm


def glm_cases():
    x = [[1, i % 4 - 1, i // 4 % 2] for i in range(16)]
    weights = [1, 2, 3, 1, 3, 1, 2, 1] * 2
    offsets = [0.1, 0, -0.3, 0.2, 0.5, 0, -0.5, 0.3] * 2
    count = [0, 1, 3, 2, 1, 3, 0, 6, 2, 1, 4, 6, 0, 3, 2, 5]
    positive = [y + 2 for y in count]
    binary = [0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1]
    fam = sm.families
    cases = []
    for name, family, y, scale in [
        ("Poisson", fam.Poisson(), count, 1.0),
        ("QuasiPoisson", fam.Poisson(), count, "X2"),
        ("Binomial", fam.Binomial(), binary, 1.0),
        ("Gamma", fam.Gamma(link=fam.links.Log()), positive, "X2"),
        ("InverseGaussian", fam.InverseGaussian(link=fam.links.Log()), positive, "X2"),
        ({"NegativeBinomial": {"alpha": 0.4}}, fam.NegativeBinomial(alpha=0.4), count, 1.0),
        ({"Tweedie": {"power": 1.5}}, fam.Tweedie(var_power=1.5), count, "X2"),
    ]:
        # Analytic weights keep the residual degrees of freedom at n - p.
        fit = sm.GLM(y, x, family=family, var_weights=weights, offset=offsets).fit(
            scale=scale, tol=1e-13, tol_criterion="params", maxiter=300
        )
        assert fit.converged and fit.df_resid == len(x) - len(x[0])
        cases.append(dict(family=name, y=y, beta=fit.params.tolist(), se=fit.bse.tolist(),
                          fitted=fit.fittedvalues.tolist(), dispersion=fit.scale,
                          deviance=fit.deviance))
    return dict(x=np.ravel(x).tolist(), weights=weights, offsets=offsets, cases=cases)


def credibility(losses, weights):
    def mean(xs, ws):
        return F(sum(x*w for x, w in zip(xs, ws)), sum(ws))

    # Pairwise differences avoid the centered sums used in production.
    def scatter(xs, ws):
        return sum(a*b*(x-y)**2 for (x, a), (y, b) in combinations(zip(xs, ws), 2))

    totals = list(map(sum, weights))
    means = list(map(mean, losses, weights))
    within = sum(F(scatter(xs, ws), sum(ws)) for xs, ws in zip(losses, weights))
    epv = within / sum(len(row)-1 for row in losses)
    between = scatter(means, totals) - sum(totals)*(len(means)-1)*epv
    vhm = max(F(0), between / (2*sum(a*b for a, b in combinations(totals, 2))))
    z = [w / (w + epv/vhm) if vhm else F(0) for w in totals]
    grand = mean(means, z if vhm else totals)
    estimates = [a*x + (1-a)*grand for a, x in zip(z, means)]
    return dict(losses=losses, weights=weights, epv=epv, vhm=vhm, z=z,
                grand=grand, estimates=estimates)


if __name__ == "__main__":
    cases = [
        credibility([[1, 3, 7], [9, 15], [7, 14, 12, 16]], [[1, 7, 1], [3, 4], [2, 1, 3, 2]]),
        credibility([[1, 4], [2, 3]], [[1, 1], [1, 1]]),
        credibility([[2, 2], [8, 10]], [[10**18, 10**18], [1, 1]]),
        credibility([[8, 10], [2, 2]], [[1, 1], [10**18, 10**18]]),
    ]
    result = dict(statsmodels=statsmodels.__version__, numpy=np.__version__,
                  glm=glm_cases(), credibility=cases)
    path = Path(__file__).resolve().parents[1] / "tests/fixtures/pricing_oracles.json"
    path.write_text(json.dumps(result, indent=2, default=float, allow_nan=False) + "\n")
