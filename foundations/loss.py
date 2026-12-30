import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
        answer = (y_true*np.log(y_pred) + (1-y_true)*(np.log(1-y_pred))) 
        summ = -1 * np.sum(answer)
        return round(summ / y_true.size, 4)

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # here we average over a one classess' size(row size)
        y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
        answer = -1 *  np.sum(y_true * np.log(y_pred))
        return round(answer / y_true.shape[0], 4)