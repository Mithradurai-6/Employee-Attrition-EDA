import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("train.csv")

print(df.head())

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nInfo:")
print(df.info())

print("\nSummary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

sns.set_style("whitegrid")

plt.figure(figsize=(8,5))
sns.histplot(df['Age'], bins=20, kde=True)
plt.title("Age Distribution")
plt.savefig("age_distribution.png")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x='Gender', data=df)
plt.title("Gender Distribution")
plt.savefig("gender_distribution.png")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x='Attrition', data=df)
plt.title("Attrition Distribution")
plt.savefig("attrition_distribution.png")
plt.show()

plt.figure(figsize=(10,5))
sns.countplot(
    y='Job Role',
    data=df,
    order=df['Job Role'].value_counts().index
)
plt.title("Employee Count by Job Role")
plt.savefig("jobrole_distribution.png")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(
    x='Attrition',
    y='Monthly Income',
    data=df
)
plt.title("Monthly Income vs Attrition")
plt.savefig("income_vs_attrition.png")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(
    x='Attrition',
    y='Years at Company',
    data=df
)
plt.title("Years at Company vs Attrition")
plt.savefig("years_vs_attrition.png")
plt.show()

plt.figure(figsize=(8,5))
sns.countplot(
    x='Work-Life Balance',
    hue='Attrition',
    data=df
)
plt.title("Work-Life Balance vs Attrition")
plt.savefig("wlb_vs_attrition.png")
plt.show()

plt.figure(figsize=(8,5))
sns.countplot(
    x='Job Satisfaction',
    hue='Attrition',
    data=df
)
plt.title("Job Satisfaction vs Attrition")
plt.savefig("jobsatisfaction_vs_attrition.png")
plt.show()

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(12,8))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)
plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x=df['Monthly Income'])
plt.title("Outliers in Monthly Income")
plt.savefig("income_outliers.png")
plt.show()

with open("insights.txt", "w") as file:
    file.write("EMPLOYEE ATTRITION EDA INSIGHTS\n")
    file.write("==============================\n\n")
    file.write("1. Analyzed employee demographic information.\n")
    file.write("2. Studied factors influencing employee attrition.\n")
    file.write("3. Examined relationship between income and attrition.\n")
    file.write("4. Investigated impact of job satisfaction.\n")
    file.write("5. Evaluated work-life balance influence.\n")
    file.write("6. Identified correlations among numerical features.\n")
    file.write("7. Visualized workforce trends and patterns.\n")

print("EDA Completed Successfully!")