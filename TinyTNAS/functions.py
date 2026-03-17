import json

import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime
import pandas as pd
## MAX RESOLUTION OF SENSOR.

## FUNCTION FOR NORMALIZATION OF THE DATASET
def min_max_scaler(value, maxVal, minVal, ran=[-1, 1]):
    return (ran[1] - ran[0]) * (value - minVal) / (maxVal - minVal) + ran[0]

def scale_all(df, scaling, source, SP_SCALING_RANGES, SW_SCALING_RANGES):
    
    #NO SCALING
    if scaling is None:
        return df
    
    #SCALING TO MAX RANGES OF THE DATASET
    if scaling is False:
        max_ranges = {'x_acc': df['x_acc'].abs().max(), 'y_acc': df['y_acc'].abs().max(), 'z_acc': df['z_acc'].abs().max(), 'x_gyro': df['x_gyro'].abs().max(), 'y_gyro': df['y_gyro'].abs().max(), 'z_gyro': df['z_gyro'].abs().max()}
        df_copy = df.copy()
        for column in ['x_acc', 'y_acc', 'z_acc', 'x_gyro', 'y_gyro', 'z_gyro']:
            max_range = max_ranges[column]
            df_copy[column] = df_copy[column].apply(lambda x: min_max_scaler(x, max_range, -max_range))
        return df_copy

    #SCALING TO MAX RANGES OF THE SENSORS
    scaling_ranges = SW_SCALING_RANGES if source == "sw" else SP_SCALING_RANGES
    
    def scale_acc(value):
        scaling_range = scaling_ranges['acc_max_res']
        return min_max_scaler(value, scaling_range, -scaling_range)
    
    def scale_gyro(value):
        scaling_range = scaling_ranges['gyro_max_res']
        return min_max_scaler(value, scaling_range, -scaling_range)
    
    df_copy = df.copy()
    
    df_copy[['x_acc', 'y_acc', 'z_acc']] = df_copy[['x_acc', 'y_acc', 'z_acc']].applymap(scale_acc)
    df_copy[['x_gyro', 'y_gyro', 'z_gyro']] = df_copy[['x_gyro', 'y_gyro', 'z_gyro']].applymap(scale_gyro)
    return df_copy


#FUNCTION FOR STANDARDIZATION OF THE DICT OF DATAFRAMES
def standardize_all(df, std=None):
    if std is None:
        return df
    df_copy = df.copy()
    for column in ['x_acc', 'y_acc', 'z_acc', 'x_gyro', 'y_gyro', 'z_gyro']:
        mean = df_copy[column].mean()
        std = df_copy[column].std()
        if std != 0:
            df_copy[column] = (df_copy[column] - mean) / std
    return df_copy


##FUNCTION FOR WINDOWING THE DATASET
def windowing(df, window_size, window_shift, mapping):
    features = df.iloc[1:, :-2].values
    labels = np.array([mapping[label] for label in df.iloc[1:, -1].values])
    num_samples = len(features)
    num_windows = (num_samples - window_size) // window_shift + 1
    windowed_features = np.array([features[i*window_shift : i*window_shift + window_size] for i in range(num_windows)])
    windowed_labels = np.array([labels[i*window_shift : i*window_shift + window_size] for i in range(num_windows)])
    return windowed_features, windowed_labels

def saving_results(results, run_name):
    os.makedirs("runs", exist_ok=True)
    with open(f"runs/results_{run_name}.json", "w") as f:
        json.dump(results, f, indent=4)

def store_windowed_data(windowed_data, ground_truth, path=None):
    def store_as_npy(path, data):
        with open(path, 'wb') as f:
            np.save(f, np.array(data)) 
    
    for desc, data in windowed_data.items():
        subject = desc.split('_')[0]
        subject_path = os.path.join(path, subject)
        if not os.path.exists(subject_path):
            os.makedirs(subject_path)

        store_as_npy(os.path.join(subject_path, f'{desc}.npy'), data)
        store_as_npy(os.path.join(subject_path, f'{desc}_gt.npy'), ground_truth[desc])
