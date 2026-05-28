import pandas as pd
import seaborn as sns
import numpy as np

df = sns.load_dataset('titanic')
df_1 = df.head(10).copy()

print("Titanic head(10):")
print(df_1)

np.random.seed(42)  # for reproducibility

random_df = pd.DataFrame({
    'passenger_id': range(1, 11),
    'ticket_price': np.random.randint(500, 3000, size=10),
    'travel_class': np.random.choice(['Economy', 'Business'], size=10)
})

print("\nRandom Data:")
print(random_df)
df_1['passenger_id'] = range(1, 11)
merged_df = pd.merge(df_1, random_df, on='passenger_id', how='inner')
print("\nMerged Dataset (INNER JOIN):")
print(merged_df)
merged_left = pd.merge(df_1, random_df, on='passenger_id', how='left')
merged_right = pd.merge(df_1, random_df, on='passenger_id', how='right')
merged_outer = pd.merge(df_1, random_df, on='passenger_id', how='outer')
print("\nMerged Dataset (LEFT JOIN):")
print(merged_left)
print("\nMerged Dataset (RIGHT JOIN):")
print(merged_right)
print("\nMerged Dataset (OUTER JOIN):")
print(merged_outer)

