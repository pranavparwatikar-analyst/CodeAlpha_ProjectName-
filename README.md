import pandas as pd
import matplotlib.pyplot as plt
# Update file path as needed
df = pd.read_csv("mobile_price_classification.csv")

# 3. Basic Data Exploration
print("First 5 rows:\n", df.head())
print("\nDataset Info:\n")
print(df.info())
print("\nSummary Statistics:\n", df.describe())

# Check missing values
print("\nMissing Values:\n", df.isnull().sum())


# 4. Distribution of Target Variable
plt.figure()
df['price_range'].value_counts().sort_index().plot(kind='bar')
plt.title("Distribution of Price Range")
plt.xlabel("Price Range (0=Low, 3=High)")
plt.ylabel("Count")
plt.show()

# 5. Average RAM by Price Range
avg_ram = df.groupby('price_range')['ram'].mean()

plt.figure()
avg_ram.plot(kind='bar')
plt.title("Average RAM by Price Range")
plt.xlabel("Price Range")
plt.ylabel("Average RAM (MB)")
plt.show()

# 6. Correlation Heatmap
corr = df.corr()
plt.figure()
plt.imshow(corr, cmap='coolwarm', interpolation='none')
plt.colorbar()
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.title("Correlation Heatmap")
plt.show()


# 7. RAM vs Price Range (Box Plot)
plt.figure()
df.boxplot(column='ram', by='price_range')
plt.title("RAM Distribution by Price Range")
plt.suptitle("")  # remove default title
plt.xlabel("Price Range")
plt.ylabel("RAM (MB)")
plt.show()

# 8. Battery Power vs Price Range
plt.figure()
df.boxplot(column='battery_power', by='price_range')
plt.title("Battery Power by Price Range")
plt.suptitle("")
plt.xlabel("Price Range")
plt.ylabel("Battery Power (mAh)")
plt.show()

# 9. Scatter Plot: RAM vs Battery
plt.figure()
plt.scatter(df['ram'], df['battery_power'])
plt.title("RAM vs Battery Power")
plt.xlabel("RAM")
plt.ylabel("Battery Power")
plt.show()

# 10. Feature Importance Insight (Correlation with Target)
corr_target = df.corr()['price_range'].sort_values(ascending=False)

print("\nCorrelation with Price Range:\n", corr_target)

plt.figure()
corr_target.plot(kind='bar')
plt.title("Feature Correlation with Price Range")
plt.xlabel("Features")
plt.ylabel("Correlation")
plt.show()

