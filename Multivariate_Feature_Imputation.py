from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
import pandas as pd
import numpy as np

data = pd.DataFrame({
    'Age': [20, 21, 22, 23, np.nan, 25, 26, 27, 28, 29, np.nan, 50],
    'Salary': [
        30000, 32000, 34000, 36000, 38000, np.nan,
        42000, 44000, 46000, 48000, 50000, 60000
    ],
    'Experience': [1, 2, 3, 4, 5, 6, np.nan, 8, 9, 10, 11, 20]
})

print(f"Here is the data with missing values:\n{data}")

imputer = IterativeImputer(random_state=0)
data[:] = imputer.fit_transform(data)

print(f"Here is the data without missing values:\n{data}")
