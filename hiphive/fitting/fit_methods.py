"""
Linear model regression methods


TODO:
HuberRegression robust vs outliers
ElasticNet

"""


import numpy as np
from sklearn.linear_model import Lasso, BayesianRidge, ARDRegression
from sklearn.model_selection import KFold


def fit_L2(X, y):
    """ Wrapper to numpys lstsq fit

    Parameters
    -----------
    X : matrix
        Fit matrix
    y : array
        Target array

    Returns
    ----------
    a : array
        L2 fitted parameters

    """
    return np.linalg.lstsq(X, y)[0]


def fit_lasso(X, y, alphas=np.logspace(-6, -0.3, 50), fold=10, max_iter=500, verbose=False):
    """ Wrapper to sklearns lasso.

    Alpha parameter is optimized via grid search and test score is computed
    using kfold validation.

    TODO
    ----
    Maybe this should be renamed to lasso_optimize_alpha
    and we should add a fit_lasso for a single alpha method

    Parameters
    -----------
    X : matrix
        Fit matrix
    y : array
        Target array
    alphas : array
        values of alphas to evaluate
    fold : int
        Number of times to fold dataset when computing test score

    Returns
    ----------
    a : array
        Lasso fitted parameters for optimal alpha
    alpha_min : float
        alpha value that minimizes mae for test set
    mae_path : array
        mean absolute error for each alpha value

    """

    # Alpha grid search
    lasso = Lasso(max_iter=max_iter)
    kf = KFold(n_splits=fold, shuffle=False)

    MAE_path = []
    for i, alpha in enumerate(alphas):
        if verbose:
            print('Alpha Search: %d / %d' % (i, len(alphas)), end='\r', flush=True)
        lasso.alpha = alpha
        cv_fold = []
        for train, test in kf.split(X):
            X_train, X_test = X[train], X[test]
            y_train, y_test = y[train], y[test]
            lasso.fit(X_train, y_train)
            MAE = np.mean(np.abs(y_test - np.dot(X_test, lasso.coef_)))
            cv_fold.append(MAE)
        MAE_path.append(np.mean(cv_fold))
    MAE_path = np.array(MAE_path)
    alpha_min = alphas[np.argmin(MAE_path)]

    if verbose:
        print('')

    # Make final fit
    lasso.alpha = alpha_min
    lasso.fit(X, y)
    return lasso.coef_, alpha_min, MAE_path


def fit_bayesian_ridge(X, y):
    """ Wrapper to sklearns bayesian ridge

    Parameters
    -----------
    X : matrix
        Fit matrix
    y : array
        Target array

    Returns
    ----------
    a : array
        Bayesian Ridge fitted parameters

    """
    bayesian_ridge = BayesianRidge()
    bayesian_ridge.fit(X, y)
    return bayesian_ridge.coef_


def fit_ardr(X, y):
    """ Wrapper to sklearns automatic relevance determination regression

    Parameters
    -----------
    X : matrix
        Fit matrix
    y : array
        Target array

    Returns
    ----------
    a : array
        ARDR fitted parameters

    """
    ardr = ARDRegression()
    ardr.fit(X, y)
    return ardr.coef_
