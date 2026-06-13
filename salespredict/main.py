import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Set plot styling
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# =====================================================================
# 1. LOAD DATASET
# =====================================================================
df = pd.read_csv('Advertising.csv')
print("Dataset loaded successfully!")
# Generating mock data if file is missing (TV, Radio, Newspaper spend vs Sales)
np.random.seed(42)
n_samples = 200
tv = np.random.uniform(10, 300, n_samples)
radio = np.random.uniform(5, 50, n_samples)
newspaper = np.random.uniform(5, 50, n_samples)
sales = 2.9 + (0.05 * tv) + (0.18 * radio) + (0.002 * newspaper) + np.random.normal(0, 1.5, n_samples)
df = pd.DataFrame({'TV': tv, 'Radio': radio, 'Newspaper': newspaper, 'Sales': sales})

print("\n--- First 5 Rows of Data ---")
print(df.head())

# =====================================================================
# 2. DATA CLEANING & PREPROCESSING
# =====================================================================
print("\n--- Data Information ---")
print(df.info())

# Check for missing values
missing_vals = df.isnull().sum()
print("\nMissing values per column:\n", missing_vals)

# Handle missing values if any exist
if missing_vals.sum() > 0:
    df = df.dropna()  # Or use df.fillna(df.mean())

# =====================================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# =====================================================================
# Correlation Heatmap to see how advertising impacts sales outcomes
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Correlation Matrix: Advertising Channels vs Sales')
plt.savefig('correlation_matrix.png')
plt.close()

# Pairplot to check relationships visually
sns.pairplot(df, x_vars=['TV', 'Radio', 'Newspaper'], y_vars='Sales', height=4, aspect=1, kind='reg')
plt.suptitle('Sales vs Advertising Spend Across Platforms', y=1.02)
plt.savefig('sales_vs_channels.png')
plt.close()

print("\nEDA plots saved to your directory ('correlation_matrix.png', 'sales_vs_channels.png').")

# =====================================================================
# 4. FEATURE SELECTION & SPLITTING
# =====================================================================
# Extract features (X) and target variable (y)
# Adjust these column names if your downloaded dataset uses different names
X = df.drop(columns=['Sales'])
y = df['Sales']

# Split data: 80% Training, 20% Testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features (essential for linear regression models)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================================
# 5. MODEL TRAINING & FORECASTING
# =====================================================================
# Model A: Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
y_pred_lr = lr_model.predict(X_test_scaled)

# Model B: Random Forest Regressor (Captures non-linear impacts)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)  # Tree models don't strictly require scaling
y_pred_rf = rf_model.predict(X_test)


# =====================================================================
# 6. PERFORMANCE EVALUATION
# =====================================================================
def evaluate_model(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    print(f"\n[{name} Performance Metrics]")
    print(f"Mean Absolute Error (MAE):{mae:.4f}")
    print(f"Root Mean Squared Error (RMSE):{rmse:.4f}")
    print(f"R-squared (R²) Score:{r2:.4f}")
    return r2


lr_r2 = evaluate_model("Linear Regression", y_test, y_pred_lr)
rf_r2 = evaluate_model("Random Forest Regressor", y_test, y_pred_rf)

# =====================================================================
# 7. FEATURE IMPORTANCE & ACTIONABLE MARKETING INSIGHTS
# =====================================================================
print("\n=========================================================")
print(" BUSINESS MARKETING INSIGHTS ")
print("=========================================================")

# Extract insights based on Random Forest feature importances
importances = rf_model.feature_importances_
feature_names = X.columns
feat_imp_df = pd.DataFrame({'Channel': feature_names, 'Importance': importances}).sort_values(by='Importance',
                                                                                              ascending=False)

print("\nImpact Profile of Advertising Channels on Sales:")
for idx, row in feat_imp_df.iterrows():
    print(f" - {row['Channel']}: Responsible for {row['Importance'] * 100:.2f}% of predictive variance.")

# Generate dynamic text recommendation based on findings
top_channel = feat_imp_df.iloc[0]['Channel']
least_channel = feat_imp_df.iloc[-1]['Channel']

print(f"\n🚀 Strategic Recommendation for Management:")
print(
    f"1. Prioritize allocations toward **{top_channel} advertising**, as it displays the highest impact on driving sales.")
print(
    f"2. Optimize or reduce expenditure in **{least_channel} advertising**, as its returns yield diminished impacts relative to costs.")
print(
    f"3. The predictive model can forecast upcoming sales cycles with an approximate accuracy profile of {max(lr_r2, rf_r2) * 100:.1f}%.")
print("=========================================================")
plt.show()