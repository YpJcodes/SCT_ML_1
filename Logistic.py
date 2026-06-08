import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

try:
    data = pd.read_csv('./train.csv')
except FileNotFoundError:
    print("Error: Please ensure 'train.csv' is in the same directory as this script.")
    exit()


features = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
target = 'SalePrice'

X = data[features]
y = data[target]


X = X.fillna(X.median())


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


mae = mean_absolute_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("="*40)
print("          RESULTS SECTION")
print("="*40)
print(f"Mean Absolute Error (MAE) : ${mae:,.2f}")
print(f"Root Mean Squared Error   : ${rmse:,.2f}")
print(f"R-squared (R2) Score      : {r2:.4f}")
print("="*40)

print("\n--- SAMPLE INPUT (New House Data) ---")
sample_input = X_test.head(3).copy()
print(sample_input.to_string(index=False))

print("\n--- SAMPLE OUTPUT (Predicted vs Actual Prices) ---")
sample_results = pd.DataFrame({
    'Predicted_Price': y_pred[:3],
    'Actual_Price': y_test.head(3).values
})
sample_results['Predicted_Price'] = sample_results['Predicted_Price'].apply(lambda x: f"${x:,.2f}")
sample_results['Actual_Price'] = sample_results['Actual_Price'].apply(lambda x: f"${x:,.2f}")
print(sample_results.to_string(index=False))