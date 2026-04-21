import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import json
import pandas as pd
from dataset.utils import data_loading as dl
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import functions as f
from sklearn.utils import class_weight


#MAX VALUES RANGE SENSOR FOR MINMAX SCALING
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
WINDOW_SHIFT = WINDOW_SIZE // 4 #OVERLAP
scaling = None #True to normalize to max ranges of sensors, None to not normalize the data, False to normalize to max ranges of the dataset
standardize = True #True to standardize the data, None to not standardize the data
MAPPING = {'SEATED': 0, 'STANDING_UP': 1, 'WALKING': 2, 'TURNING': 3, 'SITTING_DOWN': 4}
train_split = 0.8 #percentage of patients to use for training, the rest will be used for test/validation depending on val_split
val_split = 0 #percentage of patients to use for validation, the rest will be used for test, if 0 all the patients not in train will be used for test

#DATA LOADING ########################################################################################
print("Loading data...")
path = os.path.join("TinyTNAS", "dataset", "DATA")
set_data_acc = dl.load_data(path=path)
#convert the dict of dataframes to two dataframes with a column for the description and a column for the dataframe, one containins sp and the other sw data

sp_dataframe = pd.concat([df.assign(description=key) for key, df in set_data_acc.items() if 'sp' in key], ignore_index=True)
sw_dataframe = pd.concat([df.assign(description=key) for key, df in set_data_acc.items() if 'sw' in key], ignore_index=True)
print(f"Data loading completed. Total records: {len(sp_dataframe)} for sp and {len(sw_dataframe)} for sw.")
print(f"Example of loaded data:\n{sp_dataframe.head()}")

def add_magnitude_features(df):
    df = df.copy()
    
    df['acc_mag'] = np.sqrt(
        df['x_acc']**2 + df['y_acc']**2 + df['z_acc']**2
    )
    
    df['gyro_mag'] = np.sqrt(
        df['x_gyro']**2 + df['y_gyro']**2 + df['z_gyro']**2
    )
    
    return df

# adding two new features (preprocessing)
sp_dataframe = add_magnitude_features(sp_dataframe)
sw_dataframe = add_magnitude_features(sw_dataframe)

#SPLITTING TRAIN/TEST DF
lista_pazienti = list(dict.fromkeys([key.split('_')[0] for key in set_data_acc.keys()]))
train_subjects, val_subjects = train_test_split(lista_pazienti, train_size=train_split, random_state=42)

val_sp = sp_dataframe[
    sp_dataframe["description"].str.split('_').str[0].isin(val_subjects)
]

train_sp = sp_dataframe[
    sp_dataframe["description"].str.split('_').str[0].isin(train_subjects)
]

val_sw = sw_dataframe[
    sw_dataframe["description"].str.split('_').str[0].isin(val_subjects)
]

train_sw = sw_dataframe[
    sw_dataframe["description"].str.split('_').str[0].isin(train_subjects)
]

#DATA STANDARDIZATION ########################################################################################
print("Standardizing data...") if standardize is not None else print("Skipping standardization of data...")
train_sp_clean, mean_sp, std_sp = f.standardize_all(train_sp, std=standardize, col=['x_acc','y_acc','z_acc','x_gyro','y_gyro','z_gyro','acc_mag','gyro_mag'])
train_sw_clean, mean_sw, std_sw = f.standardize_all(train_sw, std=standardize, col=['x_acc','y_acc','z_acc','x_gyro','y_gyro','z_gyro','acc_mag','gyro_mag'])

#applying the standardization to the test set using the mean and std of the training set, to avoid data leakage
if standardize is not None:
    val_sp = val_sp.copy()
    val_sw = val_sw.copy()
    num_cols_sp = ['x_acc','y_acc','z_acc','x_gyro','y_gyro','z_gyro','acc_mag','gyro_mag']
    val_sp[num_cols_sp] = (val_sp[num_cols_sp] - mean_sp) / std_sp

    num_cols_sw = ['x_acc','y_acc','z_acc','x_gyro','y_gyro','z_gyro','acc_mag','gyro_mag']
    val_sw[num_cols_sw] = (val_sw[num_cols_sw] - mean_sw) / std_sw

#DATA NORMALIZATION##################################################################################
print("Skipping scaling of data...") if scaling is None else print("Scaling with dataset ranges") if scaling is not True else print("Scaling with max ranges")
train_sp_clean = f.scale_all(train_sp_clean, scaling=scaling, source='sp', SP_SCALING_RANGES=SP_SCALING_RANGES, SW_SCALING_RANGES=SW_SCALING_RANGES, col=['x_acc','y_acc','z_acc','x_gyro','y_gyro','z_gyro','acc_mag','gyro_mag'])
train_sw_clean = f.scale_all(train_sw_clean, scaling=scaling, source='sw', SP_SCALING_RANGES=SP_SCALING_RANGES, SW_SCALING_RANGES=SW_SCALING_RANGES, col=['x_acc','y_acc','z_acc','x_gyro','y_gyro','z_gyro','acc_mag','gyro_mag'])
val_sp = f.scale_all(val_sp, scaling=scaling, source='sp', SP_SCALING_RANGES=SP_SCALING_RANGES, SW_SCALING_RANGES=SW_SCALING_RANGES, col=['x_acc','y_acc','z_acc','x_gyro','y_gyro','z_gyro','acc_mag','gyro_mag'])
val_sw = f.scale_all(val_sw, scaling=scaling, source='sw', SP_SCALING_RANGES=SP_SCALING_RANGES, SW_SCALING_RANGES=SW_SCALING_RANGES, col=['x_acc','y_acc','z_acc','x_gyro','y_gyro','z_gyro','acc_mag','gyro_mag'])

#scaling minmax magnitude features to the max ranges of the sensors, to avoid that they have a different scale from the other features, which could cause problems to the model
if scaling is True:
    sp_acc = np.sqrt(3) * SP_SCALING_RANGES['acc_max_res']
    sp_gyro = np.sqrt(3) * SP_SCALING_RANGES['gyro_max_res']
    sw_acc = np.sqrt(3) * SW_SCALING_RANGES['acc_max_res']
    sw_gyro = np.sqrt(3) * SW_SCALING_RANGES['gyro_max_res']
    train_sp_clean['acc_mag'] = f.min_max_scaler(train_sp_clean['acc_mag'], sp_acc, -sp_acc)
    train_sp_clean['gyro_mag'] = f.min_max_scaler(train_sp_clean['gyro_mag'], sp_gyro, -sp_gyro)
    train_sw_clean['acc_mag'] = f.min_max_scaler(train_sw_clean['acc_mag'], sw_acc, -sw_acc)
    train_sw_clean['gyro_mag'] = f.min_max_scaler(train_sw_clean['gyro_mag'], sw_gyro, -sw_gyro)
    val_sp['acc_mag'] = f.min_max_scaler(val_sp['acc_mag'], sp_acc, -sp_acc)
    val_sp['gyro_mag'] = f.min_max_scaler(val_sp['gyro_mag'], sp_gyro, -sp_gyro)
    val_sw['acc_mag'] = f.min_max_scaler(val_sw['acc_mag'], sw_acc, -sw_acc)
    val_sw['gyro_mag'] = f.min_max_scaler(val_sw['gyro_mag'], sw_gyro, -sw_gyro)    
print(f"\nExample of standardized SP test data:\n{val_sp.head()}")

#DATA WINDOWING ########################################################################################

if (val_split != 0):
    val_subjects, test_subjects = train_test_split(val_subjects, train_size=val_split, random_state=42)
    val_sp_clean = val_sp[val_sp["description"].str.split('_').str[0].isin(val_subjects)]
    test_sp_clean = val_sp[val_sp["description"].str.split('_').str[0].isin(test_subjects)]
    X_test, Y_test, y_test_tran = f.windowing_dataset(test_sp_clean, window_size=WINDOW_SIZE, window_shift=WINDOW_SHIFT, mapping=MAPPING)
    X_val, Y_val, y_val_tran = f.windowing_dataset(val_sp_clean, window_size=WINDOW_SIZE, window_shift=WINDOW_SHIFT, mapping=MAPPING)
else:
    X_test, Y_test, y_test_tran = f.windowing_dataset(val_sp, window_size=WINDOW_SIZE, window_shift=WINDOW_SHIFT, mapping=MAPPING)
    X_val = None
    Y_val = None
    y_val_tran = None
    test_subjects = val_subjects


X,Y,y_tran = f.windowing_dataset(train_sp_clean, window_size=WINDOW_SIZE, window_shift=WINDOW_SHIFT, mapping=MAPPING)


# Cartella principale
cartella = "windowed_data"
os.makedirs(cartella, exist_ok=True)

# Sottocartelle
sottocartelle = ["train", "test", "val"]

for i in sottocartelle:
    nome = os.path.join(cartella, i)
    os.makedirs(nome, exist_ok=True)
    
    if i == "train":
        np.save(os.path.join(nome, "X_train.npy"), X)
        np.save(os.path.join(nome, "Y_train.npy"), Y)
        np.save(os.path.join(nome, "Y_train_purity.npy"), y_tran)
    elif i == "test":
        np.save(os.path.join(nome, "X_test.npy"), X_test)
        np.save(os.path.join(nome, "Y_test.npy"), Y_test)
        np.save(os.path.join(nome, "Y_test_purity.npy"), y_test_tran)
    elif i == "val":
        if X_val is not None:
            np.save(os.path.join(nome, "X_val.npy"), X_val)
            np.save(os.path.join(nome, "Y_val.npy"), Y_val)
            np.save(os.path.join(nome, "Y_val_purity.npy"), y_val_tran)

out_labels = {}

for label_name, label_id in MAPPING.items():
    out_labels[label_name] = np.sum(Y == label_id)

metadata = {
    "train_subjects": train_subjects,
    "val_subjects": val_subjects if val_split != 0 else None,
    "test_subjects": test_subjects,
    "standardized": standardize,
    "scaling": scaling,
    "window_size": WINDOW_SIZE,
    "window_shift": WINDOW_SHIFT,
    "mapping": MAPPING,

    "train_shape": {
        "X": X.shape,
        "Y": Y.shape,
        "Y_transition": y_tran.shape
    },

    "val_shape": None if X_val is None else {
        "X": X_val.shape,
        "Y": Y_val.shape,
        "Y_transition": y_val_tran.shape
    },

    "test_shape": {
        "X": X_test.shape,
        "Y": Y_test.shape,
        "Y_transition": y_test_tran.shape
    },

    "label_distribution_train": {k: int(v) for k, v in out_labels.items()}
}
print(metadata)

# Salvataggio del file JSON
metadata_path = os.path.join(cartella, "metadata.json")
with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=4)

print(f"Metadata salvati in {metadata_path}")