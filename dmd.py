import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Load the diamonds dataset
df = sns.load_dataset('diamonds')
print("Original Data:")
print(df.info())

# Select numerical features
features = ['carat', 'depth', 'table']
target = 'price'

# Scaling
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df[features])

scaled_df = pd.DataFrame(scaled_data, columns=features)

# Separate features and target
X = scaled_df
Y = df[target]

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Model
model = LinearRegression()
model.fit(X_train, Y_train)

# Predictions
y_pred = model.predict(X_test)

# Predict for a new diamond (example)
# carat=1.0, depth=61, table=57
sample_prediction = model.predict(scaler.transform([[1.0, 61, 57]]))
print("Sample Prediction (Price):", sample_prediction)

# Evaluation
mse = mean_squared_error(Y_test, y_pred)
mae = mean_absolute_error(Y_test, y_pred)
r2 = r2_score(Y_test, y_pred)
accuracy = model.score(X_test, Y_test)  # R² score

print("R2 Score:", r2)
print("Mean Squared Error:", mse)
print("Mean Absolute Error:", mae)
print("Model Score (R²):", accuracy)

# Linear Regression on Diamonds Dataset
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load dataset
data = sns.load_dataset("diamonds")

# 2. Feature & target
X = data[['carat']]
y = data['price']

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Train linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Predictions
y_pred = model.predict(X_test)

# 6. Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# 7. Visualization
X_sorted = np.sort(X.values, axis=0)
y_curve = model.predict(X_sorted)

plt.figure(figsize=(8, 5))
plt.scatter(X, y, alpha=0.3, label="Actual Data")
plt.plot(X_sorted, y_curve, color="red", linewidth=2, label="Linear Fit")
plt.xlabel("Carat")
plt.ylabel("Price")
plt.title("Linear Regression on Diamonds Dataset")
plt.legend()
plt.show()
