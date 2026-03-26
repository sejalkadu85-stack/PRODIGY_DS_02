import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv("titanic.csv")
print(df.head())
print(df.shape)
print(df.info())
print(df.describe())
print(df.isnull().sum())

df.dropna(subset=["Embarked"],inplace=True)
df["Cabin"].fillna("Unknown",inplace=True)
df["Age"].fillna(df["Age"].mean(),inplace=True)
print(df.isnull().sum())

print(df.duplicated().sum())
 
plt.figure(figsize=(8,4))
sns.histplot(df["Age"],kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")


plt.figure(figsize=(8,4))
sns.countplot(data=df,x="Sex",hue="Sex")
plt.title("Count of People Gender wise")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.legend(title="Survived",loc="upper right")

plt.figure(figsize=(8,6))
ax=sns.countplot(data=df,x="Sex",hue="Survived",palette='viridis')
plt.title('Survival count by Gender',fontsize=15)
plt.xlabel('Gender',fontsize=12)
plt.ylabel('Count',fontsize=12)
plt.legend(title='Survived',labels=['No','Yes'])


plt.figure(figsize=(8,4))
sns.scatterplot(data=df,x="Age",y="Fare",hue="Age")
plt.title("Scatter plot of Age and Fare")
plt.xlabel("Age")
plt.ylabel("Fare")
plt.legend(title="Survived")
plt.tight_layout()
plt.show()