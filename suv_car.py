import numpy as np
import streamlit as st
import pickle 

scaler = pickle.load(open("suv_car_scaler.pkl", "rb"))
model = pickle.load(open("suv_car_model.pkl", "rb"))


with st.container():
    st.image("suv_car.webp", width=350)

st.title("SUV car purchasing prediction")
st.write("This app predicts whether a customer would purchase a SUV car based on their Age and Salary")

age = st.slider("adjust age : ", min_value=18, max_value=100, step=1, value=30)
salary = st.slider("Adjust Salary : ", min_value=10000, max_value=200000, step=1000, value=50000)

new_X = np.asarray([[age,salary]])
new_X_scaled = scaler.transform(new_X)
new_X_pred = model.predict(new_X_scaled)

if new_X_pred[0]==1 :
    st.success("This person can purchase suv car")
else :
    st.warning("Person CANNOT purchase suv car")  