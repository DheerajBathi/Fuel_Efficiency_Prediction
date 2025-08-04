import pandas as pd

# Your data loading code here (assuming you're loading a CSV or any other data)
df = pd.read_csv(r"C:\Users\Bhavya G\Desktop\BHAVYA\in-house project\fuel\extended_auto_mpg.csv")

# Check the columns in your DataFrame to ensure they match the expected names
# print("Columns in DataFrame:", df.columns)

# List the columns you're working with (features + target)
features = ['cylinders', 'displacement', 'horsepower', 'weight', 'acceleration', 'model year']
target = 'mpg'

# Check for missing data in the relevant columns (features + target)
print("Missing data count in relevant columns:")
print(df[features + [target]].isna().sum())

# Clean up any extra spaces in the column names (if there are any)
df.columns = df.columns.str.strip()  # Remove leading/trailing spaces

# Now, try dropping the rows with missing values
df = df.dropna(subset=features + [target])

# Check the DataFrame after dropping the missing rows
print("DataFrame after dropping rows with missing values:")
print(df.head())
