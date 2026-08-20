import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
# Load the dataset
data = pd.read_csv("data/weather.csv")

# Check for missing values
print("Missing values:")
print(data.isnull().sum())

# Check for duplicate rows
print("\nDuplicate rows:")
print(data.duplicated().sum())
# Remove duplicate rows if any
data = data.drop_duplicates()

print("\nData after cleaning:")
print(data)
print("\nAverage Temperature:")
print(data["Temperature"].mean())

print("\nAverage Humidity:")
print(data["Humidity"].mean())

print("\nAverage Wind Speed:")
print(data["Wind_Speed"].mean())

print("\nTotal Rainfall:")
print(data["Rainfall"].sum())
# Hottest day
hottest_day = data.loc[data["Temperature"].idxmax()]

print("\nHottest Day:")
print(hottest_day)

# Coldest day
coldest_day = data.loc[data["Temperature"].idxmin()]

print("\nColdest Day:")
print(coldest_day)
print("\nStarting visualization")
# Temperature over time
plt.figure(figsize=(10, 5))

plt.plot(data["Date"], data["Temperature"], marker="o")

plt.title("Temperature Over Time")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("graphs/temperature_over_time.png")
plt.show()
print("Temperature graph completed")
# Rainfall over time
plt.figure(figsize=(10, 5))

plt.bar(data["Date"], data["Rainfall"])

plt.title("Rainfall Over Time")
plt.xlabel("Date")
plt.ylabel("Rainfall (mm)")

plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/rainfall_over_time")
plt.show()
# Temperature vs Humidity
plt.figure(figsize=(8, 5))

plt.scatter(data["Humidity"], data["Temperature"])

plt.title("Temperature vs Humidity")
plt.xlabel("Humidity (%)")
plt.ylabel("Temperature (°C)")

plt.tight_layout()
plt.savefig("graphs/temperature_vs_humidity")

plt.show()
# Calculate correlation
correlation = data["Temperature"].corr(data["Humidity"])

print("\nCorrelation between Temperature and Humidity:")
print(correlation)# Calculate correlation
correlation = data["Temperature"].corr(data["Humidity"])

print("\nCorrelation between Temperature and Humidity:")
print(correlation)


# Select numerical columns
weather_data = data[[
    "Temperature",
    "Humidity",
    "Wind_Speed",
    "Rainfall"
]]

# Calculate correlations
correlation_matrix = weather_data.corr()

# Create heatmap
plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Weather Variables Correlation")
plt.tight_layout()
plt.savefig("graphs/correlation_heatmap")

plt.show()
# Features (inputs)
X = data[["Humidity", "Wind_Speed", "Rainfall"]]

# Target (what we want to predict)
y = data["Temperature"]

print("\nFeatures:")
print(X)

print("\nTarget:")
print(y)
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data:", len(X_train))
print("Testing data:", len(X_test))
# Create the model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("\nModel training completed!")
# Make predictions
y_pred = model.predict(X_test)

print("\nActual temperatures:")
print(y_test.values)

print("\nPredicted temperatures:")
print(y_pred)
# Calculate Mean Absolute Error
mae = mean_absolute_error(y_test, y_pred)

# Calculate R² score
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("-----------------")
print("Mean Absolute Error:", mae)
print("R² Score:", r2)
# Predict temperature for new weather conditions

new_weather = pd.DataFrame(
    [[70, 12, 5]],
    columns=["Humidity", "Wind_Speed", "Rainfall"]
)

predicted_temperature = model.predict(new_weather)

print("\nNew Weather Conditions:")
print("Humidity: 70%")
print("Wind Speed: 12 km/h")
print("Rainfall: 5 mm")

print("\nPredicted Temperature:",
      round(predicted_temperature[0], 2), "°C")
print("\n reached the end of the program!")