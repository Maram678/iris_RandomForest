import streamlit as st

st.title("My First Streamlit App")

st.write("Welcome to Streamlit!")

name = st.text_input("Enter your name")

if name:
    st.success(f"Hello {name}")

age = st.slider("Select your age", 1, 100, 25)

st.write("Your age is:", age)

if st.button("Click Me"):
    st.balloons()