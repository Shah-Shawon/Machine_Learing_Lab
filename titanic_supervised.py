import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay



df = pd.read_csv("Titanic-Dataset.csv")

# print(df.head())
# print(df.shape)
# print(df.isnull().sum())
# print(df.duplicated().sum())

# print(df["Survived"].unique())

# print(df.columns.tolist())
# print(df["Age"])
# print(df["Age"].unique())
# print(df["Age"].value_counts())
# print(df["Sex"].value_counts())
# print(df.dtypes)

print(df.head())
print(df.shape)
print(df.info())


print(df.isnull().sum())

print("Duplicates: ", df.duplicated().sum())

df = df.drop_duplicates()


df["Age"] = df["Age"].fillna(df["Age"].median())

print(df.isnull().sum())

df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df = df.drop(columns=["PassengerId","Name","Ticket","Cabin"],axis=1)

le = LabelEncoder()

df["Sex"] = le.fit_transform(df["Sex"])

df = pd.get_dummies(
    df,
    columns=["Embarked"],
    drop_first=True
)

print(df.isnull().sum())

X = df.drop(columns=["Survived"],axis=1)
y = df["Survived"]

X_scaled = StandardScaler().fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.scatter(X_pca[:,0],X_pca[:,1],c=y)
plt.show()


X_train, X_test, y_train, y_test = train_test_split(
    X,y,
    test_size=0.3,
    random_state=42,
    stratify=y,
)

rf = RandomForestClassifier(n_estimators=100,random_state=42,oob_score=True)
rf.fit(X_train,y_train)
rf_pred = rf.predict(X_test)
rf_accuray = accuracy_score(y_test,rf_pred)

print("OOB Score: ", rf.oob_score_)
print("OOB Error: ", 1-rf.oob_score_)
print("RF Accuracy: ", rf_accuray)
print(classification_report(y_test,rf_pred))


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.fit_transform(X_test)

svm = SVC(kernel="rbf",random_state=42)
svm.fit(X_train_scaled,y_train)
svm_pred = svm.predict(X_test_scaled)
svm_accuracy = accuracy_score(y_test, svm_pred)

print("SVM Accuracy: ", svm_accuracy)
print(classification_report(y_test,svm_pred))