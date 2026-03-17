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
WINDOW_SIZE = 186
WINDOW_SHIFT = WINDOW_SIZE // 2
scaling = None #True to normalize to max ranges of sensors, None to not normalize the data, False to normalize to max ranges of the dataset
standardize = True #True to standardize the data, None to not standardize the data
MAPPING = {'SEATED': 0, 'STANDING_UP': 1, 'WALKING': 2, 'TURNING': 3, 'SITTING_DOWN': 4}

#DATA LOADING ########################################################################################
print("Loading data...")
path = os.path.join("TinyTNAS", "dataset", "DATA")
set_data_acc = dl.load_data(path=path)
#convert the dict of dataframes to two dataframes with a column for the description and a column for the dataframe, one containins sp and the other sw data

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


#DATA WINDOWING ########################################################################################
print("Windowing only sp data...")
windowed_data = {}
windowed_data_labels = {}
for key in sp_data_clean_dict:
    windowed_features, windowed_labels = f.windowing(sp_data_clean_dict[key], window_size=WINDOW_SIZE, window_shift=WINDOW_SHIFT, mapping=MAPPING)
    windowed_data[key] = windowed_features
    # majority voting for windowedlabels
    windowed_data_labels[key] = np.array([np.bincount(window).argmax() for window in windowed_labels])


## VISUALIZATION OF THE DATASET (aggiungere le finestre sopra il plot per vedere come viene finetrat il dataset)
out = {"total number of windows": {sum(len(windowed_data[key]) for key in windowed_data)},
       "total number of window labels": {sum(len(windowed_data_labels[key]) for key in windowed_data_labels)},
       "example of windowed data shape": {windowed_data[key].shape},
       "corresponding labels shape": {windowed_data_labels[key].shape},
       "total number of window SEATED labeled": {sum(len(windowed_data_labels[key][windowed_data_labels[key] == 0]) for key in windowed_data_labels)},
       "total number of window STANDING_UP labeled": {sum(len(windowed_data_labels[key][windowed_data_labels[key] == 1]) for key in windowed_data_labels)},
       "total number of window WALKING labeled": {sum(len(windowed_data_labels[key][windowed_data_labels[key] == 2]) for key in windowed_data_labels)},
       "total number of window TURNING labeled": {sum(len(windowed_data_labels[key][windowed_data_labels[key] == 3]) for key in windowed_data_labels)},
       "total number of window SITTING_DOWN labeled": {sum(len(windowed_data_labels[key][windowed_data_labels[key] == 4]) for key in windowed_data_labels)}}
print(out)


##SPLIT TRAINING AND TESTING DATASETdict.fromkeys
pazienti = list(dict.fromkeys([key.split('_')[0] for key in windowed_data.keys()]))
train_subjects, test_subjects = train_test_split(pazienti, train_size=0.8, random_state=42)
print(f"Train subjects: {train_subjects}")
print(f"Test subjects: {test_subjects}")

X = np.array([])
Y = np.array([])
X_test = np.array([])
Y_test = np.array([])
for key in windowed_data:
    subject = key.split('_')[0]
    if subject in train_subjects:
            if X.size == 0:
                X = windowed_data[key]
                Y = windowed_data_labels[key]
            else:
                X = np.concatenate((X, windowed_data[key]), axis=0)
                Y = np.concatenate((Y, windowed_data_labels[key]), axis=0)
    elif subject in test_subjects:
            if X_test.size == 0:
                X_test = windowed_data[key]
                Y_test = windowed_data_labels[key]
            else:
                X_test = np.concatenate((X_test, windowed_data[key]), axis=0)
                Y_test = np.concatenate((Y_test, windowed_data_labels[key]), axis=0)


print(f"Data splitting completed")
print(f"Training data shape: {X.shape}, {Y.shape}")
print(f"Testing data shape: {X_test.shape}, {Y_test.shape}")
###################### CALCOLO DEI PESI DELLE CLASSI PER GESTIRE LO SBILANCIAMENTO #############################

# Calcolo dei pesi inversamente proporzionali alla frequenza applicando esplicitamente la formula: wi​ = N / (K * ni) dove:
# - N è il numero totale di campioni nel dataset.
# - K è il numero totale di classi.
# - ni è il numero di campioni appartenenti alla classe i-esima.

import numpy as np

# conteggio campioni per classe
classes, counts = np.unique(Y, return_counts=True)

N = len(Y)        # numero totale campioni
K = len(classes)  # numero classi

# calcolo pesi inversamente proporzionali
class_weights = {}

for i, n_i in zip(classes, counts):
    class_weights[i] = N / (K * n_i)

print("Class weights:", class_weights)

input("Data loading and preprocessing is completed. Press Enter to continue...")
# Time bound Hardware Aware Neural Architecture Serach ################################################## 

# Creating a instance of TinyTNAS and Neural Architecture Searching ---

# -  train_ds : training dataset as (X,Y)
# -  val_ds   : validation dataset as (X,Y)
# - input_shape : input shape of the features
# - num_class   : number of classes
# - learning_rate : learning rate for the optimization
# - constraints_specs : hardware constarins for  ram, flash and mac


batch_size=32
input_shape = (X.shape[1:])
learning_rate = 0.001

train_ds = (X,Y)
val_ds = (X_test,Y_test)

num_class = 5
# Set lossf based on the format of your target labels:
# - If your target labels are one-hot encoded, use lossf = 1 for categorical crossentropy.
# - If your target labels are integers (i.e., class indices), use lossf = 0 for sparse categorical crossentropy.
lossf = 0


constraints_specs= {"ram"   : 1024*20,    # 'ram' in bytes
                    "flash" : 1024*64,    # 'flash' in bytes
                    "macc"  : 60*1000 }


algo = TinyTNAS(train_ds=train_ds,val_ds=None,input_shape = input_shape,
                num_class = num_class,learning_rate = learning_rate, constraints_specs= constraints_specs)

start_time_sec = datetime.now()

# Perform Neural Architecture Search ---
# The algo.search method explores various neural network architectures with the following parameters and suggest the best among them:
# - epochs: Number of epochs to train each candidate architecture. More epochs generally lead to better-trained models.
# - search_time_minute: The maximum duration (in minutes) allowed for the search process. The algorithm will attempt to find the best architecture within this time frame.


results = algo.search(epochs=10,  lossf = lossf , search_time_minute=2)
end_time_sec = datetime.now()
elapsed_time_minute = (end_time_sec - start_time_sec)/60.0
print(f"Elapsed time minute: {elapsed_time_minute}")



best_k = results[0]
best_c = results[1]
best_acc = results[2]
best_ram = results[3]
best_flash = results[4]
best_macc = results[5]
architecure_explored_count = algo.explored_model_count
architecture_search_path = algo.feasible_solutions
architecure_explored = algo.explored_model_configs
infeasible_architectures = algo.infeasible_configarations



data  = {
    "best_k" : best_k,
    "best_c" : best_c,
    "best_acc" : best_acc,
    "best_ram" : best_ram,
    "best_flash" : best_flash,
    "best_macc" : best_macc,
    "architecure_explored_count" : architecure_explored_count,
    "architecture_search_path" : architecture_search_path,
    "architecure_explored" : architecure_explored,
    "infeasible_architectures" : infeasible_architectures
}

print(data)


#Full Training with the Best Architecture #########################################################

# After executing the algorithm, the best model identified will be trained with sufficient epochs
# to maximize its generalization capabilities.

file_path = "bestmodel.h5"
checkpoint = ModelCheckpoint(file_path, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
early = EarlyStopping(monitor="val_accuracy", mode="max", patience=5, verbose=1)
redonplat = ReduceLROnPlateau(monitor="val_accuracy", mode="max", patience=3, verbose=2)
callbacks_list = [checkpoint, early, redonplat]  # early


best_model,_,_,_ = BuildModelwithSpecs(k=best_k,c=best_c,num_class = num_class , ds = train_ds ,  input_shape = input_shape,learning_rate = learning_rate , lossf=lossf)
print(best_model)

#################### Codice commentato come descritto da mail ##########################
#max_val_Acc = ModelTraning(best_model,train_ds,val_ds , epochs = 500)
#print(max_val_Acc)

training_log = best_model.fit(X, Y, validation_data=val_ds, epochs=500, batch_size=batch_size, callbacks=callbacks_list,class_weight=class_weights, verbose=1)

###################### CONFUSION MATRIX AND CLASSIFICATION REPORT #############################

best_model.load_weights("bestmodel.h5")

# Predizioni del modello
Y_pred_probs = best_model.predict(X_test)
Y_pred = np.argmax(Y_pred_probs, axis=1)  # Conversione da one-hot a classe

target_names = ['SEATED', 'STANDING_UP', 'WALKING', 'TURNING', 'SITTING_DOWN']
print("Classification Report:")
print(classification_report(Y_test, Y_pred, target_names=target_names, digits=4))

# Matrice di confusione
cm = confusion_matrix(Y_test, Y_pred)
run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
if scaling is None:
    scaling_desc = "No scaling"
else:
    if scaling is True:
        scaling_desc = "Scaling with max ranges"
    else:
        scaling_desc = "Scaling with dataset max ranges"

if standardize is None:
    standardize_desc = "No standardization"
else:
    standardize_desc = "Standardization with dataset ranges"

def summarize_model_from_json(model_json):
    """
    Prende un modello Keras in formato JSON (da model.to_json())
    e ritorna una lista di dict leggibile con name, tipo, output shape e num params
    """
    model_dict = json.loads(model_json)
    summary = []

    for layer in model_dict["config"]["layers"]:
        layer_summary = {
            "name": layer["name"],
            "type": layer["class_name"],
            "output_shape": layer["config"].get("batch_input_shape") if layer["class_name"] == "InputLayer" else layer["config"].get("units", None),
            "activation": layer["config"].get("activation", None)
        }
        summary.append(layer_summary)

    return summary

readable_summary = summarize_model_from_json(best_model.to_json())

results = {
    "run_name": run_name,
    "train_subjects": train_subjects,
    "test_subjects": test_subjects,
    "window_size": WINDOW_SIZE,
    "window_shift": WINDOW_SHIFT,
    "training_data_shape": {
        "X": X.shape,
        "Y": Y.shape
    },
    "testing_data_shape": {
        "X_test": X_test.shape,
        "Y_test": Y_test.shape
    },
    "scaling": scaling_desc,
    "standardization": standardize_desc,
    "model_summary": readable_summary,
    "report": classification_report(
        Y_test,
        Y_pred,
        target_names=target_names,
        digits=4,
        output_dict=True
    )
}

f.saving_results(results, run_name)

history = training_log.history

epochs = range(1, len(history['loss']) + 1)

plt.figure(figsize=(12,5))

# -------- LOSS --------
plt.subplot(1,2,1)
plt.plot(epochs, history['loss'], label='Training Loss')
plt.plot(epochs, history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training vs Validation Loss')
plt.legend()
plt.grid(True)

# -------- ACCURACY --------
plt.subplot(1,2,2)
plt.plot(epochs, history['accuracy'], label='Training Accuracy')
plt.plot(epochs, history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training vs Validation Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()

print("Numero di epoche eseguite:", len(history['loss']))

# Visualizzazione della matrice di confusione
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Confusion Matrix')
plt.show()