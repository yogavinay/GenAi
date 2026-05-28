import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Create the data
data = pd.DataFrame({'Age': [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, np.nan, 50]})

print(f"Here is the data with missing value:\n {data}")

# Calculate the median
median = data['Age'].median()

# Replace the missing values with median
data['Age'] = data['Age'].fillna(median)

# Print the data without missing value
print(f"Here is the data without missing value:\n {data}")
