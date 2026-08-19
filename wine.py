import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from scipy.optimize import linear_sum_assignment


df = pd.read_csv("wine.csv")

X = df.drop("Wine",axis=1)
y = df["Wine"]

#========PCA=========
X_scaled = StandardScaler().fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.scatter(
    X_pca[:,0],
    X_pca[:,1],
    c = y
)
plt.title("PCA")
plt.xlabel("pc1")
plt.ylabel("pc2")
plt.show()


X_train, X_test, y_train, y_test = train_test_split(
    X,y,
    test_size=0.3,
    random_state=42
)

rf = RandomForestClassifier(n_estimators=10,random_state=42)
rf.fit(X_train,y_train)
rf_pred =rf.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("Random Fores Accuracy: ", rf_accuracy)
print(classification_report(y_test,rf_pred))

ConfusionMatrixDisplay.from_predictions(y_test,rf_pred)
plt.title("Confusion Matrix for rf")
plt.xlabel("true label")
plt.ylabel("prediction label")
plt.show()

#Svm
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

svm = SVC()
svm.fit(X_train_scaled, y_train)
svm_pred = svm.predict(X_test_scaled)
svm_accuracy = accuracy_score(y_test,svm_pred)

print("SVM Accuracy: ", svm_accuracy)
print(classification_report(y_test,svm_pred))


ConfusionMatrixDisplay.from_predictions(y_test,svm_pred)
plt.title("Confusion Matrix for svm")
plt.xlabel("true label")
plt.ylabel("prediction label")
plt.show()


# print(df.head())
# print(df.info())
# print(df["Wine"])

