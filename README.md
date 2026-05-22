# Modeling-Car-Insurance-Claim-Outcomes
Built a machine learning model to predict whether car insurance customers will file a claim during their policy period. Evaluated individual features to identify the single best-performing predictor based on accuracy, helping support a simple and production-ready insurance risk model.

# Import required modules
import pandas as pd
import numpy as np
from statsmodels.formula.api import logit
import seaborn as sns
import matplotlib.pyplot as plt

# Import the csv file
df = pd.read_csv('car_insurance.csv')

# Explore the dataset and find missing values
print(df.describe())
print(df.isna().sum())
print(df['credit_score'])
print(df['annual_mileage'])

# Check for the distribution of the columns with missing data
print(df['annual_mileage'].describe())
print(df['credit_score'].describe())
sns.histplot(x='annual_mileage', data = df)
plt.show()
sns.histplot(x='credit_score', data = df)
plt.show()

# Since the data is normally distribted, fill in the null values with the mean of the respective columns
df['credit_score'] = df['credit_score'].fillna(df['credit_score'].mean())
df['annual_mileage'] = df['annual_mileage'].fillna(df['annual_mileage'].mean())

# Create a list to store models
models = []
features = df
features = features.drop(columns =["id", "outcome"])

# Modeling with a for loop
for x in features.columns:
    formula = f"outcome ~ {x}"
    model = logit(formula, data=df).fit()
    print(f"Logit model for {x}:")
    print(model.summary())
    models.append(model)

# Initailize the accuracy column
accuracies = []

# Create the list of accuracies using the models list
for x in models:
    conf_matrix = x.pred_table()
    TP = conf_matrix[1,1]
    TN = conf_matrix[0,0]
    FP = conf_matrix[0,1]
    FN = conf_matrix[1,0]
    accuracy = (TP + TN) / (TP + FP + TN + FN)
    accuracies.append(accuracy)

# Find the index of the best feature (i.e. highest accuracy)
best_index = (accuracies.index(max(accuracies)))   

best_feature = features.columns[best_index]
best_accuracy = accuracies[best_index]

# Create a dataframe (best_feature_df) and store the values of the best feature and accuracy
best_feature_df = pd.DataFrame({'best_feature':[best_feature],
                               'best_accuracy':[best_accuracy]})

print(best_feature_df)
