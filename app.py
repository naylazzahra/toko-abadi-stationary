import streamlit as st
import pandas as pd
import pickle

# ====================================
# Load Model dan Scaler
# ====================================
with open("model_kmeans.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.title("Clustering Produk - Toko Abadi Stationary")
st.write("Aplikasi untuk menentukan cluster barang.")

# ====================================
# INPUT USER
# ====================================
price = st.number_input("Harga Produk", min_value=0)
monthly_sales = st.number_input("Penjualan Bulanan", min_value=0)
stock_level = st.number_input("Stok Barang", min_value=0)

if st.button("Prediksi Cluster"):
    input_data = [[price, monthly_sales, stock_level]]
    scaled = scaler.transform(input_data)
    
    cluster = model.predict(scaled)[0]

    st.success(f"Produk ini masuk ke **Cluster {cluster}**")

uploaded = st.file_uploader("Upload dataset untuk ditampilkan (opsional)", type=["csv"])
if uploaded:
    df = pd.read_csv(uploaded)
    st.write(df)
