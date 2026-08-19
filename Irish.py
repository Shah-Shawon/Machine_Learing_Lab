import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.svm import SVC


df = pd.read_csv("Iris.csv")

X = df.drop("Species",axis=1)
y = df["Species"]



#========PCA=========
X_scaled = StandardScaler().fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
y_numeric = pd.factorize(y)[0]
plt.scatter(
    X_pca[:,0],
    X_pca[:,1],
    c = y_numeric
)
plt.title("PCA")
plt.xlabel("pc1")
plt.ylabel("pc2")
plt.show()


#print(df.head())
#print(df.info())
#print(df["Species"])


X_train, X_test, y_train, y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state= 42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

rf = RandomForestClassifier(n_estimators=100,oob_score=True ,random_state=42)

rf.fit(X_train,y_train)
rf_pred = rf.predict(X_test)
rf_accuracy = accuracy_score(y_test,rf_pred)

print("OOB score: ", rf.oob_score_)
print("OOB error: ", 1-rf.oob_score_)

print("Random Forest Accuracy: ",rf_accuracy)
print(classification_report(y_test,rf_pred))


ConfusionMatrixDisplay.from_predictions(y_test, rf_pred)

plt.title("Random Forest Confusion Matrix")
plt.show()

svm = SVC()
svm.fit(X_train_scaled, y_train)

svm_pred = svm.predict(X_test_scaled)

svm_accuracy = accuracy_score(y_test, svm_pred)

print("SVM Accuracy: ",svm_accuracy)
print(classification_report(y_test,svm_pred))


ConfusionMatrixDisplay.from_predictions(
    y_test,
    svm_pred,
    cmap = "Blues"
)
plt.title("SVM Confusion Matrix")
plt.tight_layout()
plt.show()