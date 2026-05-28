import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

data = pd.DataFrame({
    'Age': [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, np.nan, 50]
})

print(f"Here is the data with missing value:\n {data}")

imputer = IterativeImputer()

data['Age'] = imputer.fit_transform(data[['Age']])

print(f"Here is the data without missing value:\n {data}")
