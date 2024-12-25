import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

cancer_data = load_breast_cancer()
df = pd.DataFrame(cancer_data['data'], columns=cancer_data['feature_names'])
df['target'] = cancer_data['target']

X = df[cancer_data.feature_names].values
y = df['target'].values
print(df.head())
plt.plot(X,y)
plt.title("cancer data")
plt.show()
model = LogisticRegression(solver='liblinear')
model.fit(X, y)
print( model.predict([X[0]]))
#print(model.score(X, y))
if  model.predict([X[0]]) == [0]:
  print("malignant")
