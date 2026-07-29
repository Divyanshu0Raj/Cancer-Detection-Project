
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import mlflow.pyfunc

app = FastAPI()

model = mlflow.pyfunc.load_model(
model_uri="models:/CancerDetectionModel/1"
)

class CancerData(BaseModel):
    radius_mean: float
    texture_mean: float
    perimeter_mean: float
    area_mean: float
    smoothness_mean: float
    compactness_mean: float
    concavity_mean: float
    concave_points_mean: float
    symmetry_mean: float
    fractal_dimension_mean: float
    radius_se: float
    texture_se: float
    perimeter_se: float
    area_se: float
    smoothness_se: float
    compactness_se: float
    concavity_se: float
    concave_points_se: float
    symmetry_se: float
    fractal_dimension_se: float
    radius_worst: float
    texture_worst: float
    perimeter_worst: float
    area_worst: float
    smoothness_worst: float
    compactness_worst: float
    concavity_worst: float
    concave_points_worst: float
    symmetry_worst: float
    fractal_dimension_worst: float


@app.post("/predict")
def predict(data: CancerData):

    df = pd.DataFrame([data.model_dump()])

    df = df.rename(columns={
        'concave_points_mean': 'concave points_mean',
        'concave_points_se': 'concave points_se',
        'concave_points_worst': 'concave points_worst'
    })

    prediction = model.predict(df)

    return {"prediction": prediction.tolist()}



