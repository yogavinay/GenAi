# Creating Data for Normalization

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# generate non-normal data (exponential Distribution)
np.random.seed(0)
df = np.random.exponential(size=1000, scale=2)
df = pd.DataFrame(df, columns=['values'])

from sklearn.preprocessing import PowerTransformer, QuantileTransformer, Normalizer

# transformers
pt_boxcox = PowerTransformer(method='box-cox', standardize=False)
pt_yeo_johnson = PowerTransformer(method='yeo-johnson', standardize=False)
qt_normal = QuantileTransformer(output_distribution='normal')

# transformations
df['Box_Cox'] = pt_boxcox.fit_transform(df[['values']] + 1)
df['Yeo_Johnson'] = pt_yeo_johnson.fit_transform(df[['values']])
df['Quantile'] = qt_normal.fit_transform(df[['values']])

# ---------------- SUBPLOTS FOR DISTRIBUTIONS ----------------
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
sns.histplot(df['values'], kde=True)
plt.title("Original Data")

plt.subplot(2, 2, 2)
sns.histplot(df['Box_Cox'], kde=True)
plt.title("Box-Cox Transformation")

plt.subplot(2, 2, 3)
sns.histplot(df['Yeo_Johnson'], kde=True)
plt.title("Yeo-Johnson Transformation")

plt.subplot(2, 2, 4)
sns.histplot(df['Quantile'], kde=True)
plt.title("Quantile Transformation (Normal)")

plt.tight_layout()
plt.show()

# ---------------- NORMALIZER SUBPLOTS ----------------
data = np.array([[1,1,1],[1,1,0],[1,0,0]])

# L1 & L2 normalization
l1 = Normalizer(norm='l1').fit_transform(data)
l2 = Normalizer(norm='l2').fit_transform(data)

plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.bar(range(len(l1[0])), l1[0])
plt.title("L1 Normalization")

plt.subplot(1, 2, 2)
plt.bar(range(len(l2[0])), l2[0])
plt.title("L2 Normalization")

plt.tight_layout()
plt.show()
 