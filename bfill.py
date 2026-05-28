import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Create the data
data = pd.DataFrame({
    'Age': [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, np.nan, 50]
})

# Print the data with missing value
print(f"Here is the data with missing value:\n {data}")

# Replace the missing values with backward fill
data['Age'] = data['Age'].bfill()

# Print the data without missing value
print(f"Here is the data without missing value:\n {data}")
