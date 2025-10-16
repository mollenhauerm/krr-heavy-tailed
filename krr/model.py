import numpy as np

class KRR:
    """
    Kernel Ridge Regression (KRR) model.

    This class implements kernel ridge regression using a provided kernel function.
    It supports fitting to training data and making predictions on new data.

    Parameters
    ----------
    kernel : callable
        A function that computes the kernel matrix. 

    Methods
    -------
    fit(x_train, y_train, alpha)
        Fit the KRR model to training data with regularization parameter alpha.
    predict(x_predict)
        Predict outputs for new input data using the fitted model.
    """

    def __init__(self, kernel):
        self._kernel = kernel

    def fit(self, x_train, y_train, alpha):
        self._alpha = alpha
        self._n_samples, self._dim = x_train.shape

        self._K =  (1 / self._n_samples) * self._kernel(x_train)
        self._K_inv = np.linalg.inv( self._K +  (self._alpha * np.eye(self._n_samples)))

        beta = lambda x: (1 / self._n_samples) * self._K_inv @ self._kernel(x_train, x)
        self._f_alpha = lambda x: beta(x).T @ y_train
    
    def predict(self, x_predict):
        return self._f_alpha(x_predict) 

