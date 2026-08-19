import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score,ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

#========DataLoad=========
df = pd.read_csv("Wine.csv")


print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns)

print("\nData types:")
print(df.dtypes)

print("\n" + "=" * 60)
print("DATA PREPROCESSING")
print("=" * 60)

print("\nMissing values:")
print(df.isnull().sum())

print("\nTotal missing values:")
print(df.isnull().sum().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

df = df.dropna()
df = df.drop_duplicates()

print("\nShape after cleaning:")
print(df.shape)

X = df.drop("Wine", axis = 1)
y = df["Wine"]

# plt.scatter(X,y,cmap="Blue")
# plt.title("Before PCA")
# plt.show()
#=======PCA==========
X_scaler = StandardScaler().fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaler)

plt.scatter(X_pca[:,0], X_pca[:,1],c = y)
plt.title("PCA")
plt.xlabel("pc1")
plt.ylabel("pc2")
plt.show()

#=======Train_test_split=======
X_train, X_test, y_train, y_test = train_test_split(
    X,y,
    test_size= 0.3,
    random_state= 42,
    stratify=y
)

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget classes:")
print(y.unique())

print("\nClass distribution:")
print(y.value_counts())


# print(df.head())
#=======RandomForest========
rf = RandomForestClassifier(n_estimators=1,random_state=42)
rf.fit(X_train,y_train)
rf_predict = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_predict)
print("RF accuracy: ",rf_acc)
print("\n summary: \n")
print(classification_report(y_test, rf_predict))

ConfusionMatrixDisplay.from_predictions(
    y_test,rf_predict
)

plt.title("Confusion Matrix for random forest")
plt.xlabel("True")
plt.ylabel("prdict")
plt.show()


importance = pd.Series(
    rf.feature_importances_,
    index = X.columns
).sort_values(ascending=False)

print(importance)



#===========SVM========
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.fit_transform(X_test)

svm = SVC()
svm.fit(X_train_scaled, y_train)
svm_pred = svm.predict(X_test_scaled)
svm_acc = accuracy_score(y_test,svm_pred)
print("svm accuracy: ", accuracy_score)
print(classification_report(y_test,svm_pred))



ConfusionMatrixDisplay.from_predictions(
    y_test,svm_pred
)

plt.title("Confusion Matrix for svm")
plt.xlabel("True")
plt.ylabel("prdict")
plt.show()