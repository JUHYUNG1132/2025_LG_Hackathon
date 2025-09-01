import numpy as np

EPSILON = 1e-8

def SMAPE_Metric(pred:np.array, truth:np.array):
    """SMAPE 스코어

    Args:
        pred (np.array): (Batch, PREDICTION) shaped predicted np array
        truth (np.array): (Batch, PREDICTION) shaped truth np array

    Returns:
        np.array: (Batch,1) shaped score per sample
    """
    numerator = np.abs(truth - pred)
    denominator = ((np.abs(pred) + np.abs(truth)) / 2) + EPSILON
    score = (numerator / denominator).mean(axis=1)
    return score.reshape(-1,1)
    
def SMAPE_AIMERS(pred:np.array, truth:np.array):
    """AImers 스코어링용, 매출이 0인 경우는 계산하지 않습니다

    Args:
        pred (np.array): (Batch, PREDICTION) shaped predicted np array
        truth (np.array): (Batch, PREDICTION) shaped truth np array

    Returns:
        np.array: (Batch,1) shaped score per sample
    """
    mask = (truth != 0)
    
    numerator = np.where(mask, np.abs(truth - pred), 0)
    denominator = np.where(mask, (np.abs(pred) + np.abs(truth)) / 2, 0)

    smape_elements = numerator / (denominator + EPSILON)
    
    n_valid_elements = mask.sum(axis=1)
    
    score_sum = smape_elements.sum(axis=1)
    score = np.divide(score_sum, n_valid_elements, where=n_valid_elements != 0)
    
    score[n_valid_elements == 0] = -1
    
    return score.reshape(-1, 1)


def MAE(pred:np.array, truth:np.array):
    """ MAE 스코어

    Args:
        pred (np.array): (Batch, PREDICTION) shaped predicted np array
        truth (np.array): (Batch, PREDICTION) shaped truth np array

    Returns:
        np.array: (Batch,1) shaped score per sample
    """
    score = np.abs(truth - pred)
    score = score.mean(axis=1)
    return score.reshape(-1,1)

def RMSE(pred:np.array, truth:np.array):
    """ RMSE 스코어

    Args:
        pred (np.array): (Batch, PREDICTION) shaped predicted np array
        truth (np.array): (Batch, PREDICTION) shaped truth np array

    Returns:
        np.array: (Batch,1) shaped score per sample
    """
    score = (truth - pred) ** 2
    score = np.sqrt(score.mean(axis=1))
    return score.reshape(-1,1)