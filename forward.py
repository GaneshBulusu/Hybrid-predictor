# -*- coding: utf-8 -*-
"""
Created on Fri Feb 20 18:05:47 2026

@author: DELL
"""

import torch
import numpy as np

def forward_batch(model, batch, scaler, return_params=False):

    x = batch["x"].unsqueeze(0)

    params = model(x)

    K0, Ea, m = params[0]

    # Your kinetic equation here
    t = batch["Time(min)"]
    n = 2.0
    alpha_pred = 1 - torch.exp(-K0 * (t ** n))

    if return_params:
        return alpha_pred, K0.item(), Ea.item(), n, m.item()


    return alpha_pred



