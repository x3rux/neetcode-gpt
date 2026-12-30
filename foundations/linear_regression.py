import numpy as np
from numpy.typing import NDArray

class Solution:

    def get_model_prediction(self, X: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        res_arr = []
        for row in X:
            res = round(np.sum(row * weights), 5)
            res_arr.append(res)
        return np.array(res_arr)

    def get_error(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64]) -> float:
        res = np.mean((model_prediction - ground_truth)**2)
        return round(res, 5)
