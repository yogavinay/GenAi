# import libraries
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler

df = {
    'age': [25, 30, 35, 40, 45],
    'height': [165, 170, 175, 180, 185],
    'weight': [55, 60, 65, 70, 75]
}

df = pd.DataFrame(df)
# Standard Scaling
scalar = StandardScaler()

scaled_df = scalar.fit_transform(df)
scaled_df

# convert this data into a pandas dataframe
scaled_df = pd.DataFrame(scaled_df, columns=df.columns)
print("Standard Scaled Data:")
print(scaled_df.head())

# Min-Max Scaling
minmax_scaler = MinMaxScaler()
minmax_scaled_df = minmax_scaler.fit_transform(df)
minmax_scaled_df = pd.DataFrame(minmax_scaled_df, columns=df.columns)
print("\nMin-Max Scaled Data:")
print(minmax_scaled_df.head())

# MaxAbs Scaling
maxabs_scaler = MaxAbsScaler()
maxabs_scaled_df = maxabs_scaler.fit_transform(df)
maxabs_scaled_df = pd.DataFrame(maxabs_scaled_df, columns=df.columns)
print("\nMaxAbs Scaled Data:")
print(maxabs_scaled_df.head())

# Min - Max Scaling

# import the scalar
scalar = MinMaxScaler()

# fit the scalar on data
scaled_df = scalar.fit_transform(df)

# convert this data into a pandas dataframe
scaled_df = pd.DataFrame(scaled_df, columns=df.columns)
scaled_df.head()
