import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
 
data = pd.DataFrame({
    'Fruit': [
        'Apple', 'Banana', 'Apple', 'Banana',
        'Apple', 'Banana', 'Apple', 'Banana',
        'Apple', 'Banana', np.nan, 'Banana'
    ]
})

print(f"Here is the data with missing value:\n {data}")

# Find the mode
mode = data['Fruit'].mode()[0]

# Replace the missing values with mode
data['Fruit'] = data['Fruit'].fillna(mode)

# Print the data without missing value
print(f"Here is the data without missing value:\n {data}")
