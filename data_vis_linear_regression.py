from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Initialize and train the model
model = LinearRegression()

# Track MSE at each iteration (if using SGD or another method)
mse_values = []

# Train the model (just an example)
model.fit(X_train, y_train)

# Calculate and store the MSE
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
mse_values.append(mse)

# Plot MSE values over time
plt.plot(mse_values)
plt.title('Loss Function (MSE) during Training')
plt.xlabel('Iteration')
plt.ylabel('MSE')
plt.show()



# Scatter plot of predicted vs actual values
plt.scatter(y_test, y_pred)
plt.xlabel('Actual Salary')
plt.ylabel('Predicted Salary')
plt.title('Predicted vs Actual Salary')
plt.show()

# Residual plot (actual - predicted)
residuals = y_test - y_pred
plt.scatter(y_pred, residuals)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Salary')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.show()



# Plot the regression coefficients for each feature
feature_names = X.columns
coefficients = model.coef_

plt.figure(figsize=(8, 6))
plt.barh(feature_names, coefficients)
plt.title('Feature Importance (Regression Coefficients)')
plt.xlabel('Coefficient Value')
plt.ylabel('Feature')
plt.show()



from sklearn.model_selection import learning_curve

train_sizes, train_scores, val_scores = learning_curve(model, X, y, cv=5)

# Plot the learning curve
plt.plot(train_sizes, train_scores.mean(axis=1), label='Training error')
plt.plot(train_sizes, val_scores.mean(axis=1), label='Validation error')
plt.xlabel('Training Set Size')
plt.ylabel('Error')
plt.title('Learning Curve')
plt.legend()
plt.show()



from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('2D PCA of the Feature Space')
plt.show()

