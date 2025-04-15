import pandas as pd
import nltk
import numpy as np
import matplotlib.pyplot as plt

nltk.download('punkt_tab')

import shap

"""# Data Loading"""

data = pd.read_csv("Dataset-Mental-Disorders.csv")


"""### Copying Original Dataset for Further Use"""

new_data = data.copy(deep=True)

"""### converting (number From 10) => (number) in columns ['Sexual Activity', 'Concentration', 'Optimisim']

### Sexual Activity
"""

for index,row in data.iterrows():
    filter_sentence = []
    sentence = row['Sexual Activity']
    words = nltk.word_tokenize(sentence)
    word = words[0]
    new_data.loc[index,'Sexual Activity'] = word


"""### Optimisim"""

for index,row in data.iterrows():
    filter_sentence = []
    sentence = row['Optimisim']
    words = nltk.word_tokenize(sentence)
    word = words[0]
    new_data.loc[index,'Optimisim'] = word


"""### Concentration"""

for index,row in data.iterrows():
    filter_sentence = []
    sentence = row['Concentration']
    words = nltk.word_tokenize(sentence)
    word = words[0]
    new_data.loc[index,'Concentration'] = word


"""### Removed Patient Number Row"""

new_data.drop(['Patient Number'],axis = 1, inplace = True)


new_data['Sexual Activity'] = new_data['Sexual Activity'].apply(lambda x: int(x))
new_data['Concentration'] = new_data['Concentration'].apply(lambda x: int(x))
new_data['Optimisim'] = new_data['Optimisim'].apply(lambda x: int(x))


"""### Copying Preprocessed Dataset for Further Use"""

Encoded_data = new_data.copy(deep=True)

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
for column in new_data.columns:
  Encoded_data[column] = le.fit_transform(new_data[column])

label1 = list(new_data['Sadness'].unique())


# Retrieve the classes and their corresponding encoding
le.fit(label1)
encoding_dict1 = {label1: index for index, label1 in enumerate(le.classes_)}

label2 = list(new_data['Mood Swing'].unique())

# Retrieve the classes and their corresponding encoding
le.fit(label2)
encoding_dict2 = {label2: index for index, label2 in enumerate(le.classes_)}

label3 = list(new_data['Optimisim'].unique())


# Retrieve the classes and their corresponding encoding
le.fit(label3)
encoding_dict3 = {label3: index for index, label3 in enumerate(le.classes_)}


label4 = list(new_data['Expert Diagnose'].unique())

# Retrieve the classes and their corresponding encoding
le.fit(label4)
encoding_dict4 = {label4: index for index, label4 in enumerate(le.classes_)}

"""# Input Output Data"""

X = Encoded_data.drop('Expert Diagnose', axis=1)
y = Encoded_data['Expert Diagnose']

"""# Scaling"""

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

"""# Training Testing Dataset split with Holdout Method"""

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.20, random_state=50)

"""# Model Training"""

from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

"""XGBoost Classifier"""

import xgboost as xgb
import joblib

modelxgb = joblib.load('Mental_Health_Disease_Model.pkl')

modelxgb.predict_proba(X_test)[0]

explainer = shap.Explainer(modelxgb)

def generate_shap_explanations(input_data, feature_names):

    shap_values = explainer(input_data)

    explanations = {}
    for i in range(shap_values.shape[-1]):  # for each class
        explanations[i] = shap.Explanation(
            values=shap_values[0, :, i],
            base_values=shap_values.base_values[0, i],
            data=input_data[0],
            feature_names=feature_names
        )
    return explanations
