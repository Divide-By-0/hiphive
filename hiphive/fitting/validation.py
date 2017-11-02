'''
Validation
'''
from sklearn.model_selection import KFold, ShuffleSplit

validation_methods = {
    'k-fold': KFold,
    'shuffle-split': ShuffleSplit,
}


class CrossValidation:
    ''' CrossValidation class '''

    def __init__(self, fit_data, fit_method='least-squares',
                 validation_method='k-fold', **kwargs):
        self._A, self._y = fit_data
        self._fit_method = fit_method
        self._validation_method = validation_method
        print(kwargs)
        self._splitter = validation_methods[validation_method](**kwargs)


    def run(self):
        ''' Computes cross-validation and final fit'''
        pass
        #for train, test in self._splitter.split():
