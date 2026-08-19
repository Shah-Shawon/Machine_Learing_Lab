
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA


df = pd.read_csv("data.csv")

# print(df.head())

# print(df.columns.unique())

# print(df.isnull().sum())

# print(df.isnull().sum().sum())

# print(df.columns.tolist())


# print(df.columns.tolist())

# print(df.shape)

# print(df["diagnosis"].unique())

X = df.drop(columns=["id", "diagnosis", "Unnamed: 32"], axis=1)
y = df["diagnosis"]

# print(X.shape)
# print(y.shape)

X_scaled = StandardScaler().fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,y,
    test_size= 0.3,
    random_state= 42,
    stratify= y
)

# pca = PCA(n_components=2)
# X_pca = pca.fit_transform(X_scaled)
# y_numeric = pd.factorize(y)[0]
# plt.scatter(X_pca[:,0],X_pca[:,1],c= y_numeric)
# plt.title("PCA")
# plt.xlabel("pc1")
# plt.ylabel("pc2")
# plt.show()

rf = RandomForestClassifier(n_estimators=50,random_state=42,oob_score= True)
rf.fit(X_train,y_train)
rf_pred = rf.predict(X_test)
rf_accuracy = accuracy_score(y_test,rf_pred)

print("OOB Score: ", rf.oob_score_)
print("OOB ERROR: ", 1- rf.oob_score_)
print(rf_accuracy)

ConfusionMatrixDisplay.from_predictions(y_test, rf_pred)
plt.show()

print(classification_report(y_test, rf_pred))


svm = SVC(kernel="rbf",random_state=42)
svm.fit(X_train,y_train)
svm_pred = svm.predict(X_test)
svm_accuracy = accuracy_score(y_test, svm_pred)

print(svm_accuracy)
print(classification_report(y_test, svm_pred))

ConfusionMatrixDisplay.from_predictions(y_test, svm_pred)
plt.show()
