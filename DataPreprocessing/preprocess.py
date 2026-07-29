from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

class Data:
    def preprocess_data(self, X):
        cat_cols = X.select_dtypes(include=['object']).columns
        num_cols = X.select_dtypes(exclude=['object']).columns

        cat_pipeline=Pipeline(steps=[
            ('imputer',SimpleImputer(strategy='most_frequent')),
            ('onehot',OneHotEncoder(handle_unknown='ignore'))
        ])

        num_pipeline=Pipeline(steps=[
            ('imputer',SimpleImputer(strategy='median')),
            ('scaler',StandardScaler())
        ])

        preprocessor=ColumnTransformer(transformers=[
            ('cat_pipeline',cat_pipeline,cat_cols),
            ('num_pipeline',num_pipeline,num_cols)
        ])

        return preprocessor
