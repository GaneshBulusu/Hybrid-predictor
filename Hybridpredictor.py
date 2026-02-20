# -*- coding: utf-8 -*-
"""
Created on Fri Feb 20 16:40:10 2026

@author: DELL
"""

import streamlit as st

# ✅ MUST BE FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="Kinetic Parameter Predictor",
    layout="wide"
)

import torch
import numpy as np
import pandas as pd
import pickle
import torch
import torch.nn as nn
from forward import forward_batch
# ==========================================
# 1. LOAD MODEL + SCALER
# ==========================================
# ============================================
# Step 4: Neural network that predicts log(K0) & log(Ea)
# ============================================

class ParamNet(nn.Module):
    def __init__(self, n_in=12, hidden=25, init_logK0=4.605, init_logEa=11.289, init_m = 1.0):

        super().__init__()

        # Shared nonlinear feature extractor
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.ReLU(),
            #nn.Linear(hidden, hidden),
            #nn.ReLU()
        )

        # Output layer: 4 parameters [logK0, logEa,n,m]
        self.out = nn.Linear(hidden, 3)

        # ---------- VERY IMPORTANT INITIALIZATION ----------
        with torch.no_grad():
            # Physical initial guesses
            self.out.bias[0] = init_logK0   # log(K0)
            self.out.bias[1] = init_logEa   # log(Ea)
            #self.out.bias[2] = torch.tensor(init_n)
            self.out.bias[2] = torch.tensor(init_m)

            # Small weights prevent numerical explosions
            self.out.weight *= 0.01

    def forward(self, x):
        h = self.net(x)
        return self.out(h)   # returns tensor([logK0, logEa])
@st.cache_resource
def load_model():
    with open("all_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    model = ParamNet(n_in=12)
    model.load_state_dict(torch.load("model_weights (1).pth", map_location="cpu"))
    model.eval()
    return model, scaler

model, all_scaler = load_model()


# ==========================================
# TIME INPUT
# ==========================================

t_eval = st.number_input("Evaluation Time (minutes)", value=30.0)
t_tensor = torch.tensor([t_eval], dtype=torch.float32)

# ==========================================
# MODE SELECTION
# ==========================================

mode = st.radio("Choose Prediction Mode", ["Single Input", "Batch (Excel Upload)"])

# ==========================================
# SINGLE INPUT MODE
# ==========================================

if mode == "Single Input":

    st.subheader("Enter 12 Input Features")

    inputs = []
    cols = st.columns(3)

    for i in range(12):
        val = cols[i % 3].number_input(f"Feature {i+1}", value=0.0)
        inputs.append(val)

    if st.button("Predict"):

        X = np.array(inputs).reshape(1, -1)
        X_scaled = all_scaler.transform(X)

        x_tensor = torch.tensor(X_scaled[0], dtype=torch.float32)

        T_scaled = X_scaled[0, -2]
        P_scaled = X_scaled[0, -1]

        batch = {
            "BatchID": 0,
            "x": x_tensor,
            "Time(min)": t_tensor,
            "alpha": None,
            "T": torch.tensor(T_scaled, dtype=torch.float32),
            "P": torch.tensor(P_scaled, dtype=torch.float32)
        }

        alpha_pred, K0, Ea, n, m = forward_batch(
            model, batch, all_scaler, return_params=True
        )

        st.success("Prediction Complete")

        st.write("### Predicted Kinetic Parameters")
        st.write(f"K0  = {K0:.4e}")
        st.write(f"Ea  = {Ea:.4f}")
        st.write(f"n   = {n:.4f}")
        st.write(f"m   = {m:.4f}")

        st.write("### Alpha Prediction")
        st.write(f"α ({t_eval} min) = {alpha_pred.item():.4f}")

# ==========================================
# BATCH MODE
# ==========================================

else:

    st.subheader("Upload Excel File (First 12 columns = inputs)")
    uploaded_file = st.file_uploader("Upload .xlsx file", type=["xlsx"])

    if uploaded_file is not None:

        df = pd.read_excel(uploaded_file)
        X = df.iloc[:, :12].values.astype(float)

        X_scaled = all_scaler.transform(X)

        alpha_all = []
        params_all = []

        for i in range(X.shape[0]):

            x_tensor = torch.tensor(X_scaled[i], dtype=torch.float32)

            T_scaled = X_scaled[i, -2]
            P_scaled = X_scaled[i, -1]

            batch = {
                "BatchID": i,
                "x": x_tensor,
                "Time(min)": t_tensor,
                "alpha": None,
                "T": torch.tensor(T_scaled, dtype=torch.float32),
                "P": torch.tensor(P_scaled, dtype=torch.float32)
            }

            alpha_pred, K0, Ea, n, m = forward_batch(
                model, batch, all_scaler, return_params=True
            )

            alpha_all.append(alpha_pred.item())
            params_all.append([K0, Ea, n, m])

        params_df = pd.DataFrame(
            params_all, columns=["K0", "Ea", "n", "m"]
        )

        out_df = pd.concat(
            [df.reset_index(drop=True), params_df], axis=1
        )

        out_df[f"alpha_{int(t_eval)}min"] = alpha_all

        st.success("Batch Prediction Complete")

        st.dataframe(out_df)

        st.download_button(
            label="Download Results",
            data=out_df.to_excel(index=False, engine="openpyxl"),
            file_name="predicted_alpha_and_params.xlsx"

        )
