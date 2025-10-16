import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import t
from sklearn.gaussian_process.kernels import RBF

from typing import Callable

from krr.model import KRR
from krr.utils import l2_err
from krr.style import set_plot_style

def run_experiment(krr: KRR, 
                   f_star: Callable, 
                   nu: int, 
                   alpha: float, 
                   train_samples: int,
                   n_runs: int,
                   noise_type :str="t",
                   x_scale: float=1) -> list:
    """
    Run repeated kernel ridge regression experiments and estimate L2 errors.

    Parameters
    ----------
    krr : KRR
        Instance of the Kernel Ridge Regression model.
    f_star : Callable
        Ground truth function to approximate.
    nu : int
        Degrees of freedom for t-distributed noise.
        If normal noise is sampled, the standard deviation is 
        chosen to be identical to a t distribution with nu degrees of freedom.
    alpha : float
        Regularization parameter for KRR.
    train_samples : int
        Number of training samples per run.
    n_runs : int
        Number of experiment repetitions.
    noise_type : str, optional
        Type of noise to add to training data ("t" for t-distribution, "gaussian" for normal). Default is "t".
    x_scale : float, optional
        Standard deviation for sampling covariates. Default is 1.

    Returns
    -------
    list of float
        List of estimated L2 errors for each run.
    """
    l2_errs = [] 
    for i in range(n_runs):

        # covariates
        NOISE_FACTOR = 1 
        x_train = np.random.normal(scale=x_scale, size = (train_samples,DIM))

        # sample noise
        if noise_type == "t":
            noise = NOISE_FACTOR * t.rvs(nu, size=train_samples).reshape(train_samples,DIM) 
        elif noise_type == "gaussian":
            t_variance = nu / (nu-2)
            scale = np.sqrt(t_variance)
            noise = NOISE_FACTOR * np.random.normal(scale=scale, size=(train_samples,DIM))

        # get labels 
        y_train = f_star(x_train) + noise
        
        # fit and get excess risk
        krr.fit(x_train, y_train , alpha)
        l2_errs.append(l2_err(krr._f_alpha, f_star, x_scale, 1000, 1))

    return l2_errs


if __name__ == "__main__":
    
    np.random.seed(1)

    # define ground truth f_star
    f_star_anchors = [[-4],
                      [-2],
                      [0],
                      [3],
                      [7]]
    f_star_coefficients = [[2],
                           [-1],
                           [-3],
                           [-1],
                           [2]]
    
    # kernel and model setup
    KERNEL_BANDWIDTH = 1
    DIM = 1 
    kernel = RBF(KERNEL_BANDWIDTH)
    krr = KRR(kernel)

    # ground truth
    f_star = lambda x: kernel(x, f_star_anchors) @ f_star_coefficients

    # experiment parameters
    alphas = [0.01, 0.3, 0.4, 0.5]
    confidence = np.linspace(0.7, .995, 1000)
    N = 20 # number of samples 
    NU = 3.0
    N_EXPERIMENT = 10000 # number of mcmc repetitions of experiment
    X_SCALE = 1 # std of covariate distribution

    set_plot_style()
    fig = plt.figure()

    # heavy tailed noise
    for alpha in alphas:

        l2_errs = run_experiment(krr, f_star, NU, alpha, N, N_EXPERIMENT, x_scale=X_SCALE, noise_type="t")
        q = np.quantile(l2_errs, confidence)
        plt.plot(confidence, q, label=f"{alpha}".format(alpha), linewidth=1.2)

    plt.legend(title=r"$\alpha$")
    ax = plt.gca()
    ymin, ymax = ax.get_ylim()
    plt.xlabel(r"confidence $1-\delta$")
    plt.ylabel(r"quantile $Q(1-\delta)$")
    plt.savefig("img/ex1_heavy.pdf")
    
    fig = plt.figure()

    # light tailed noise
    for alpha in alphas:

        l2_errs = run_experiment(krr, f_star, NU, alpha, N, N_EXPERIMENT, x_scale=X_SCALE, noise_type="gaussian")
        q = np.quantile(l2_errs, confidence)
        plt.plot(confidence, q, label=f"{alpha}".format(alpha), linewidth=1.2)

    ax = plt.gca()
    ax.set_ylim([ymin, ymax])
    plt.xlabel(r"confidence $1-\delta$")
    plt.ylabel(r"quantile $Q(1-\delta)$")
    plt.legend(title=r"$\alpha$")
    plt.savefig("img/ex1_light.pdf")
    plt.show()



