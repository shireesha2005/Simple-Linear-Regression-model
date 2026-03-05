import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# creating data
data = {
    'first_hour_likes' : [120,340,89,510,230,670,45,390,150,720,
                        280,95,440,180,560,75,320,480,210,630,
                        110,350,85,410,260,590,140,470,55,380],
    'total_views' : [8500,22000,5200,41000,15000,53000,3200,28000,10500,58000,
                     18500,6800,32000,12000,44000,4500,21000,36000,14000,49000,
                     7800,23500,5000,30000,17000,46000,9500,35000,3800,27000]
}

#converting the data into datafarme
df = pd.DataFrame(data)

#exploring data and basic statistics like (min,max,std)
#orinting frist 10 rows
print("First 5 rows of data:")
print(df.head())
print("\nBasic statistics:")
print(df.describe())

#Visualize the Data
plt.style.use('seaborn-v0_8-whitegrid')
plt.figure(figsize=(10, 6))
plt.scatter(df['first_hour_likes'], df['total_views'],
            c=df['first_hour_likes'], cmap='viridis', s=100, alpha=0.7, edgecolors='white', linewidth=1.5)
plt.colorbar(label='Likes Intensity')
plt.xlabel('First Hour Likes', fontsize=12, fontweight='bold')
plt.ylabel('Total Views', fontsize=12, fontweight='bold')
plt.title('First Hour Likes vs Total Views', fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
plt.show()

# Prepare data for training splitting the data into train data(80%) and test data(20%)
X = df[['first_hour_likes']]
y = df['total_views']

X_train,X_test,y_train,y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

#creating model
model = LinearRegression()
model.fit(X_train,y_train)

# checking slope,constant
print("\nmodel parameters:")
print("f'slope (coefficient): {model.coef_[0]:.2f}")
print(f"Intecept: {model.intercept_:.2f}")

#making predictions
new_prediction = model.predict(X_test)

print("\npredictions vs actual:")
results = pd.DataFrame({'actual': y_test, 'predictions': new_prediction.round()})
print(results)

#visualization
plt.figure(figsize=(10, 6))
plt.scatter(df['first_hour_likes'], df['total_views'],
            c='#3498db', s=100, alpha=0.7, edgecolors='white', linewidth=1.5, label='Actual Data')
X_line = np.linspace(df['first_hour_likes'].min(), df['first_hour_likes'].max(), 100).reshape(-1, 1)
plt.plot(X_line, model.predict(X_line), color='#e74c3c', linewidth=2.5, label='Regression Line')
plt.xlabel('First Hour Likes', fontsize=12, fontweight='bold')
plt.ylabel('Total Views', fontsize=12, fontweight='bold')
plt.title('Linear Regression: First Hour Likes vs Total Views', fontsize=14, fontweight='bold', pad=15)
plt.legend(fontsize=11, frameon=True, fancybox=True, shadow=True)
plt.tight_layout()
plt.show()

new_likes = 750
new_prediction = model.predict([[new_likes]])
print(f"\nRaj's Question: If I get {new_likes} first-hour likes, how many views?")
print(f"Predicted Total Views: {new_prediction[0]:,.0f}")

