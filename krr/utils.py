import numpy as np

def l2_err(f_1, f_2, covariate_scale, n_mc_samples, dim):
    """
    Estimate the L2 error between two functions using Monte Carlo sampling.
    Covariate distribution is assumed to be normal.

    Parameters
    ----------
    f_1 : callable
        First function to compare. Should accept an array of shape (n_mc_samples, dim).
    f_2 : callable
        Second function to compare. Should accept an array of shape (n_mc_samples, dim).
    covariate_scale : float
        Standard deviation for the normal distribution used to sample covariates.
    n_mc_samples : int
        Number of Monte Carlo samples to use for the estimation.
    dim : int
        Dimensionality of the covariate space.

    Returns
    -------
    float
        Estimated L2 error between f_1 and f_2 over the sampled covariates.
    """

    mc_samples = np.random.normal(scale=covariate_scale, size = (n_mc_samples, dim))
    sq_diffs = np.square(f_1(mc_samples) - f_2(mc_samples))
    avg_diffs = np.mean(sq_diffs)
    return np.sqrt(avg_diffs)

