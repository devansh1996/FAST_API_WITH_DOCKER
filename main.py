from fastapi import FastAPI
from pydantic import BaseModel,Field,computed_field
from typing import Annotated
import pickle
import pandas as pd

with open('model.pkl','rb') as f:
    model=pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer=pickle.load(f)


app=FastAPI()

@app.get('/')
def root():
    return {'message':'Hello'}

class Sms(BaseModel):
    txt:Annotated[str,Field(...,description='Enter the sms recieved')]

@app.post('/predict')
def prediction(data:Sms):
    x=vectorizer.transform([data.txt])
    pred = model.predict(x.toarray())[0]
    return {'text':data.txt, 'prediction':bool(pred)}


