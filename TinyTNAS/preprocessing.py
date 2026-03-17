import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import json
import pandas as pd
import shutil
import seaborn as sns
from TinyTNAS import TinyTNAS
from keras.callbacks import ModelCheckpoint, EarlyStopping, LearningRateScheduler, ReduceLROnPlateau
from ModelBank import *
from sklearn.metrics import classification_report, confusion_matrix
from dataset.utils import data_loading as dl
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import functions as f
from sklearn.utils import class_weight


#MAX VALUES RANGE SENSOR FOR SCALING THE DATASET
SW_SCALING_RANGES = {
    "acc_max_res": 78.4532,
    "gyro_max_res": 34.906586
}

SP_SCALING_RANGES = {
    "acc_max_res": 78.45317840576172,
    "gyro_max_res": 17.45274543762207
}

#CONSTANT FOR WINDOWING THE DATASET
WINDOW_SIZE = 128
WINDOW_SHIFT = WINDOW_SIZE // 2
scaling = False #True to normalize to max ranges of sensors, None to not normalize the data, False to normalize to max ranges of the dataset
standardize = None #True to standardize the data, None to not standardize the data

MAPPING = {'SEATED': 0, 'STANDING_UP': 1, 'WALKING': 2, 'TURNING': 3, 'SITTING_DOWN': 4}

#DATA LOADING ########################################################################################
print("Loading data...")
path = os.path.join("TinyTNAS", "dataset", "DATA")
set_data_acc = dl.load_data(path=path)
#convert the dict of dataframes to two dataframes with a column for the description and a column for the dataframe, one containins sp and the other sw data
CLEAN_PATH = os.path.join("TinyTNAS", "CLEAN_DATA", f"scaling_{scaling}_standardize_{standardize}")

sp_dataframe = pd.concat([df.assign(description=key) for key, df in set_data_acc.items() if 'sp' in key], ignore_index=True)
sw_dataframe = pd.concat([df.assign(description=key) for key, df in set_data_acc.items() if 'sw' in key], ignore_index=True)
print(f"Data loading completed. Total records: {len(sp_dataframe)} for sp and {len(sw_dataframe)} for sw.")
print(f"Example of loaded data:\n{sp_dataframe.head()}")

#DATA STANDARDIZATION ########################################################################################
print("Standardizing data...") if standardize is not None else print("Skipping standardization of data...")
sp_data_clean = f.standardize_all(sp_dataframe, std=standardize)
sw_data_clean = f.standardize_all(sw_dataframe, std=standardize)

#DATA NORMALIZATION##################################################################################
print("Skipping scaling of data...") if scaling is None else print("Scaling with dataset ranges") if scaling is not True else print("Scaling with max ranges")
sp_data_clean = f.scale_all(sp_data_clean, scaling=scaling, source='sp', SP_SCALING_RANGES=SP_SCALING_RANGES, SW_SCALING_RANGES=SW_SCALING_RANGES)
sw_data_clean = f.scale_all(sw_data_clean, scaling=scaling, source='sw', SP_SCALING_RANGES=SP_SCALING_RANGES, SW_SCALING_RANGES=SW_SCALING_RANGES)


#RICREATING THE DATASET AS A DICT OF DATAFRAMES WITH THE SAME KEY OF THE ORIGINAL DATASET, BUT WITH THE SCALED AND STANDARDIZED DATAFRAME
sp_data_clean_dict = {}
for key in set_data_acc.keys():
    if 'sp' in key:
        sp_data_clean_dict[key] = sp_data_clean[sp_data_clean['description'] == key].iloc[:, :-1].reset_index(drop=True)

sw_data_clean_dict = {}
for key in set_data_acc.keys():
    if 'sw' in key:
        sw_data_clean_dict[key] = sw_data_clean[sw_data_clean['description'] == key].iloc[:, :-1].reset_index(drop=True)
print(f"Data normalization and standardization completed. Example of cleaned data:\n{sp_data_clean_dict['s01_01_sp'].head()}")

#SAVING THE CLEANED DATASET
if not os.path.exists(CLEAN_PATH):
    os.makedirs(CLEAN_PATH)
os.chdir(CLEAN_PATH)
sp = os.path.join(CLEAN_PATH, "SP")
sw = os.path.join(CLEAN_PATH, "SW")
if not os.path.exists(sp):
    os.makedirs(sp)
if not os.path.exists(sw):
    os.makedirs(sw)
for key, df in sp_data_clean_dict.items():
    df.to_csv(os.path.join(sp, f"{key}.csv"), index=False)
for key, df in sw_data_clean_dict.items():
    df.to_csv(os.path.join(sw, f"{key}.csv"), index=False)
print(f"Cleaned data saved in {CLEAN_PATH} directory.")
