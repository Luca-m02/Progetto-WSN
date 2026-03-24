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
        return df, None, None

    df_copy = df.copy()
    means = {}
    stds = {}
    
    for column in ['x_acc', 'y_acc', 'z_acc', 'x_gyro', 'y_gyro', 'z_gyro']:
        mean = df_copy[column].mean()
        std_val = df_copy[column].std()
        if std_val != 0:
            df_copy[column] = (df_copy[column] - mean) / std_val
        means[column] = mean
        stds[column] = std_val

    return df_copy, pd.Series(means), pd.Series(stds)


def windowing_dataset(df, window_size=128, window_shift=64, mapping=None, transition_perc=0.51):
    X = []
    y = []
    if_tran = []

    for desc, group in df.groupby("description"):
        group = group.reset_index(drop=True)

        # FEATURES
        data = group.drop(columns=["description", "timestamp", "label"])
        
        # LABELS
        labels = group["label"]
        
        if mapping:
            labels = labels.map(mapping)

        for start in range(0, len(group) - window_size + 1, window_shift):
            end = start + window_size

            # finestra dati
            window = data.iloc[start:end].values
            X.append(window)

            # label finestra (majority voting)
            window_labels = labels.iloc[start:end]
            values, counts = np.unique(window_labels, return_counts=True)
            if_tran.append(1 if np.max(counts)/window_size < transition_perc else 0)

            y.append(window_labels.mode()[0])

    return np.array(X), np.array(y), np.array(if_tran)

##FUNCTION FOR WINDOWING THE DATASET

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
