'''This module provides simplified interfaces for vaiours linear model
regression methods.

Todo
----
* add HuberRegression robust vs outliers
* add ElasticNet
'''

import numpy as np
from hiphive.io.logging import hiphive_logger
try:
    from sklearn.linear_model import Lasso, BayesianRidge, ARDRegression
    from sklearn.model_selection import KFold
    # arrangement of logger assignments is owed to pep8 requirements
    logger = hiphive_logger.getChild('fit_methods')
except Exception:
    logger = hiphive_logger.getChild('fit_methods')
    logger.warning('Filed to import scitkit-learn;'
                   ' several optimizers will fail')


def fit_least_squares(X, y):
    '''Return the least-squares solution `a` to the linear problem `Xa=y`.

    This function is a wrapper to the `linalg.lstsq` function in numpy.

    Parameters
    -----------
    X : matrix / array
        fit matrix
    y : array
        target array

    Returns
    ----------
    a : array
        optimized parameters
    '''
    return np.linalg.lstsq(X, y)[0]


def fit_lasso(X, y, alpha=None, max_iter=500, **kwargs):
    '''Return the solution `a` to the linear problem `Xa=y` obtained by using
    the LASSO method as implemented in scitkit-learn.

    LASSO optimizes the following problem::

        (1 / (2 * n_samples)) * ||y - Xw||^2_2 + alpha * ||w||_1

    If `alpha is None` this function will conduct a grid search for an optimal
    alpha value.

    Parameters
    -----------
    X : matrix / array
        fit matrix
    y : array
        target array
    alpha : float
        alpha value
    max_iter : int
        maximum number of iterations for each alpha value

    Returns
    ----------
    a : array
        final parameters
    '''
    if alpha is None:
        return fit_lasso_optimize_alpha(X, y, max_iter=max_iter, **kwargs)[0]
    else:
        lasso = Lasso(alpha=alpha, max_iter=max_iter, **kwargs)
        lasso.fit(X, y)
        return lasso.coef_


def fit_lasso_optimize_alpha(X, y, alphas=None, fold=10, max_iter=500,
                             verbose=False, **kwargs):
    '''Return the solution `a` to the linear problem `Xa=y` obtained by using
    the LASSO method as implemented in scitkit-learn.

    The `alpha` parameter is optimized via grid search and the test score is
    computed using k-fold validation.

    Parameters
    -----------
    X : matrix / array
        fit matrix
    y : array
        target array
    alphas : array
        alpha values to evaluate
    fold : int
        Number of times to fold dataset when computing test score
    max_iter : int
        maximum number of iterations for each alpha value
    verbose : boolean
        if True additional information concerning the optimization process will
        be logged

    Returns
    ----------
    a : array
        final parameters for optimal alpha
    alpha_min : float
        alpha value that minimizes the mean absolute error
    mae_path : array
        mean absolute error for each alpha value
    '''

    if alphas is None:
        alphas = np.logspace(-6, -0.3, 50)

    # Alpha grid search
    lasso = Lasso(max_iter=max_iter, normalize=True, **kwargs)
    kf = KFold(n_splits=fold, shuffle=False)

    MAE_path = []
    for i, alpha in enumerate(alphas):
        lasso.alpha = alpha
        cv_fold = []
        for train, test in kf.split(X):
            X_train, X_test = X[train], X[test]
            y_train, y_test = y[train], y[test]
            lasso.fit(X_train, y_train)
            MAE = np.mean(np.abs(y_test - np.dot(X_test, lasso.coef_)))
            cv_fold.append(MAE)
        MAE_path.append(np.mean(cv_fold))

    if np.argmin(MAE_path) == 0 or np.argmin(MAE_path) == len(alphas)-1:
        logger.warning('alpha_min found at edge of grid search')
    MAE_path = np.array(MAE_path)
    alpha_min = alphas[np.argmin(MAE_path)]

    # Make final fit
    lasso.alpha = alpha_min
    lasso.fit(X, y)
    return lasso.coef_, alpha_min, MAE_path


def fit_bayesian_ridge(X, y, **kwargs):
    '''Return the solution `a` to the linear problem `Xa=y` obtained by using
    Bayesian ridge regression as implemented in scitkit-learn.

    Parameters
    -----------
    X : matrix / array
        fit matrix
    y : array
        target array

    Returns
    ----------
    a : array
        optimized parameters
    '''
    brr = BayesianRidge(**kwargs)
    brr.fit(X, y)
    return brr.coef_


def fit_ardr(X, y, threshold_lambda=1e8, **kwargs):
    '''Return the solution `a` to the linear problem `Xa=y` obtained by using
    the automatic relevance determination regression (ARDR) method as
    implemented in scitkit-learn.

    Parameters
    -----------
    X : matrix / array
        fit matrix
    y : array
        target array

    Returns
    ----------
    a : array
        optimized parameters
    '''
    ardr = ARDRegression(threshold_lambda=threshold_lambda, **kwargs)
    ardr.fit(X, y)
    return ardr.coef_
