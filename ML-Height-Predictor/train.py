import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
df = pd.read_csv('height-weight-100-records.csv')

# Features and target
X = df[['Weight']]
y = df['Height']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

# Train model
regression = LinearRegression()

regression.fit(X_train, y_train)

# Save model
pickle.dump(regression, open('model.pkl', 'wb'))

# Save scaler
pickle.dump(scaler, open('sc.pkl', 'wb'))

print("Model and scaler saved successfully")
