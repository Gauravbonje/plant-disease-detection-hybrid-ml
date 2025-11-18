from imblearn.over_sampling import SMOTE

def apply_smote(X, y):
    sm = SMOTE()
    X_res, y_res = sm.fit_resample(X, y)
    return X_res, y_res
