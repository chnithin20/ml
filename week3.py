# 3.) Study of Python  Libraries for Machine Learning Application  such as Pandas and Matplotlib.

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
# Take runtime input
num_records = int(input("Enter the number of employee records: "))
names = []
ages = []
occupations = []
salaries = []

for i in range(num_records):
    print(f"\nEnter details for Employee {i+1}:")
    name = input("Name: ")
    age = int(input("Age: "))
    occupation = input("Occupation: ")
    salary = float(input("Salary: "))
    
    names.append(name)
    ages.append(age)
    occupations.append(occupation)
    salaries.append(salary)
# Create a DataFrame from input
data = {
    'Name': names,
    'Age': ages,
    'Occupation': occupations,
    'Salary': salaries
}

df = pd.DataFrame(data)
print("\nOriginal DataFrame:")
print(df)

# Display first 2 rows
print("\nFirst 2 rows:")
print(df.head(2))

# Display basic statistics
print("\nBasic Statistics:")
print(df.describe())

# Display column names
print("\nColumn Names:")
print(df.columns)

# Add a new column (hardcoded for simplicity, or can be added via input too)
df['Experience'] = [int(input(f"Enter experience for {name}: ")) for name in df['Name']]
print("\nAfter adding Experience:")
print(df)

# Update a value
# For demonstration, update salary of second employee if exists
if len(df) >= 2:
    new_salary = float(input(f"\nEnter new salary for {df.loc[1, 'Name']}: "))
    df.loc[1, 'Salary'] = new_salary
    print(f"\nAfter updating {df.loc[1, 'Name']}'s Salary:")
    print(df)

# Filter rows
print("\nEmployees with Age > 30:")
print(df[df['Age'] > 30])

# Sort by Salary
print("\nSorted by Salary:")
print(df.sort_values(by='Salary'))

# Group by Occupation
print("\nMean Salary by Occupation:")
print(df.groupby('Occupation')['Salary'].mean())

# Save to CSV
df.to_csv('employees.csv', index=False)
print("\nSaved to employees.csv")

# Matplotlib plot
array = np.array([1, 2, 3, 4, 5])
plt.plot(array, array ** 2, marker='o', color='blue', label='y = x²')
plt.title('Simple Line Chart')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.legend()
plt.grid(True)
plt.show()
