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
WINDOW_SIZE = 64
WINDOW_SHIFT = WINDOW_SIZE // 2
scaling = None #True to normalize to max ranges of sensors, None to not normalize the data, False to normalize to max ranges of the dataset
standardize = True #True to standardize the data, None to not standardize the data
MAPPING = {'SEATED': 0, 'STANDING_UP': 1, 'WALKING': 2, 'TURNING': 3, 'SITTING_DOWN': 4}
train_split = 0.8 #perdentuale di pazienti che uso nel train set
val_split = 0 #separo soggetti che non uso in train per valutare le prestazioni della rete su soggentti che non ha mai visto, se metto 0 uso tutto il validation set sia come validation che come test set (come era prima)
percent = 0.55 #percentuale di label sul totale sotto le quali si considera la label come transizione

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

# Applica a entrambi i dataset
sp_dataframe = add_magnitude_features(sp_dataframe)
sw_dataframe = add_magnitude_features(sw_dataframe)

#SPLITTING TRAIN/TEST DF
lista_pazienti = list(dict.fromkeys([key.split('_')[0] for key in set_data_acc.keys()]))
train_subjects, val_subjects = train_test_split(lista_pazienti, train_size=train_split, random_state=42)
#fare 80 20 con media e std calcolati solo su train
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

if standardize is not None:
    val_sp = val_sp.copy()
    val_sw = val_sw.copy()
    num_cols_sp = ['x_acc','y_acc','z_acc','x_gyro','y_gyro','z_gyro','acc_mag','gyro_mag']
    val_sp[num_cols_sp] = (val_sp[num_cols_sp] - mean_sp) / std_sp

    num_cols_sw = ['x_acc','y_acc','z_acc','x_gyro','y_gyro','z_gyro','acc_mag','gyro_mag']
    val_sw[num_cols_sw] = (val_sw[num_cols_sw] - mean_sw) / std_sw

#DATA NORMALIZATION##################################################################################
print("Skipping scaling of data...") if scaling is None else print("Scaling with dataset ranges") if scaling is not True else print("Scaling with max ranges")
train_sp_clean = f.scale_all(train_sp_clean, scaling=scaling, source='sp', SP_SCALING_RANGES=SP_SCALING_RANGES, SW_SCALING_RANGES=SW_SCALING_RANGES)
train_sw_clean = f.scale_all(train_sw_clean, scaling=scaling, source='sw', SP_SCALING_RANGES=SP_SCALING_RANGES, SW_SCALING_RANGES=SW_SCALING_RANGES)
val_sp = f.scale_all(val_sp, scaling=scaling, source='sp', SP_SCALING_RANGES=SP_SCALING_RANGES, SW_SCALING_RANGES=SW_SCALING_RANGES)
val_sw = f.scale_all(val_sw, scaling=scaling, source='sw', SP_SCALING_RANGES=SP_SCALING_RANGES, SW_SCALING_RANGES=SW_SCALING_RANGES)

print(f"\nExample of standardized SP test data:\n{val_sp.head()}")

#DATA WINDOWING ########################################################################################

if (val_split != 0):
    val_subjects, test_subjects = train_test_split(val_subjects, train_size=val_split, random_state=42)
    val_sp_clean = val_sp[val_sp["description"].str.split('_').str[0].isin(val_subjects)]
    test_sp_clean = val_sp[val_sp["description"].str.split('_').str[0].isin(test_subjects)]
    X_test, Y_test, y_test_tran = f.windowing_dataset(test_sp_clean, window_size=WINDOW_SIZE, window_shift=WINDOW_SHIFT, mapping=MAPPING, transition_perc=percent)
    X_val, Y_val, y_val_tran = f.windowing_dataset(val_sp_clean, window_size=WINDOW_SIZE, window_shift=WINDOW_SHIFT, mapping=MAPPING, transition_perc=percent)
else:
    X_val, Y_val, y_val_tran = f.windowing_dataset(val_sp, window_size=WINDOW_SIZE, window_shift=WINDOW_SHIFT, mapping=MAPPING, transition_perc=percent)
    X_test = X_val
    Y_test = Y_val
    y_test_tran = y_val_tran
    test_subjects = val_subjects


X,Y,y_tran = f.windowing_dataset(train_sp_clean, window_size=WINDOW_SIZE, window_shift=WINDOW_SHIFT, mapping=MAPPING, transition_perc=percent)

##Scarto le finestre transition per il train(prova)
# Mantieni solo finestre pure (non di transizione)
# mask_pure = (y_tran == 0)

# X = X[mask_pure]
# Y = Y[mask_pure]
# y_tran = y_tran[mask_pure]

# mask_pure = (y_test_tran == 0)

# X_test = X_test[mask_pure]
# Y_test = Y_test[mask_pure]
# y_test_tran = y_test_tran[mask_pure]

# mask_pure = (y_val_tran == 0)

# X_val = X_val[mask_pure]
# Y_val = Y_val[mask_pure]
# y_val_tran = y_val_tran[mask_pure]

# print(f"Numero finestre dopo filtraggio (solo pure): {len(X)}")

## VISUALIZATION OF THE DATASET (aggiungere le finestre sopra il plot per vedere come viene finetrat il dataset)
out_labels = {}

for label_name, label_id in MAPPING.items():
    out_labels[label_name] = np.sum(Y == label_id)

out = {
    "total number of windows": len(Y) + len(Y_test),

    "feature train shape": X.shape,
    "label train shape": Y.shape,
    "total number of train transition": np.sum(y_tran),
    
    "feature validation shape": X_val.shape,
    "label validation shape": Y_val.shape,
    "total number of validation transition": np.sum(y_val_tran),
    
    "feature test shape": X_test.shape,
    "label test shape": Y_test.shape,
    "total number of test transition": np.sum(y_test_tran),

    "label distribution train": out_labels
}
print(out)


###################### CALCOLO DEI PESI DELLE CLASSI PER GESTIRE LO SBILANCIAMENTO #############################

# Calcolo dei pesi inversamente proporzionali alla frequenza applicando esplicitamente la formula: wi​ = N / (K * ni) dove:
# - N è il numero totale di campioni nel dataset.
# - K è il numero totale di classi.
# - ni è il numero di campioni appartenenti alla classe i-esima.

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
val_ds = (X_val,Y_val)

num_class = 5
# Set lossf based on the format of your target labels:
# - If your target labels are one-hot encoded, use lossf = 1 for categorical crossentropy.
# - If your target labels are integers (i.e., class indices), use lossf = 0 for sparse categorical crossentropy.
lossf = 0


constraints_specs= {"ram"   : 1024*128,    # 'ram' in bytes
                    "flash" : 1024*1024,    # 'flash' in bytes
                    "macc"  : 8000*1000 } #80000*1000


algo = TinyTNAS(train_ds=train_ds,val_ds=None,input_shape = input_shape,
                num_class = num_class,learning_rate = learning_rate, constraints_specs= constraints_specs)

start_time_sec = datetime.now()

# Perform Neural Architecture Search ---
# The algo.search method explores various neural network architectures with the following parameters and suggest the best among them:
# - epochs: Number of epochs to train each candidate architecture. More epochs generally lead to better-trained models.
# - search_time_minute: The maximum duration (in minutes) allowed for the search process. The algorithm will attempt to find the best architecture within this time frame.


results = algo.search(epochs=15,  lossf = lossf , search_time_minute=7, class_weight=class_weights)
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
early = EarlyStopping(monitor="val_accuracy", mode="max", patience=10, verbose=1)
redonplat = ReduceLROnPlateau(monitor="val_accuracy", mode="max", patience=5, verbose=2)
callbacks_list = [checkpoint, early, redonplat]  # early


best_model,_,_,_ = BuildModelwithSpecs(k=best_k,c=best_c,num_class = num_class , ds = train_ds ,  input_shape = input_shape,learning_rate = learning_rate , lossf=lossf)
print(best_model)

#################### Codice commentato come descritto da mail ##########################
#max_val_Acc = ModelTraning(best_model,train_ds,val_ds , epochs = 500)
#print(max_val_Acc)

#training_log = best_model.fit(X, Y, validation_data=val_ds, epochs=500, batch_size=batch_size, callbacks=callbacks_list,class_weight=class_weights, verbose=1)
training_log = best_model.fit(X, Y, epochs=150, batch_size=batch_size,class_weight=class_weights, verbose=1)

best_model.save("bestmodel.h5")

###################### CONFUSION MATRIX AND CLASSIFICATION REPORT #############################

best_model.load_weights("bestmodel.h5")


# Predizioni del modello
Y_pred_probs = best_model.predict(X_test)
##with np.printoptions(threshold=np.inf, precision=4):  # solo 4 decimali
# print(Y_pred_probs[:100])
Y_pred = np.argmax(Y_pred_probs, axis=1)  # Conversione da one-hot a classe

target_names = ['SEATED', 'STANDING_UP', 'WALKING', 'TURNING', 'SITTING_DOWN']
print("Classification Report:")
print(classification_report(Y_test, Y_pred, target_names=target_names, digits=4))

# Matrice di confusione Principale
cm = confusion_matrix(Y_test, Y_pred)


# Salvataggio dei risultati e del modello 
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
    "vaidation_subjects": val_subjects,
    "window_size": WINDOW_SIZE,
    "window_shift": WINDOW_SHIFT,
    "training_data_shape": {
        "X": X.shape,
        "Y": Y.shape,
        "transitions": int(np.sum(y_tran))
    },
    "val_data_shape": {
        "X_val": X_val.shape,
        "Y_val": Y_val.shape,
        "transitions": int(np.sum(y_val_tran))
    },
    "testing_data_shape": {
        "X_test": X_test.shape,
        "Y_test": Y_test.shape,
        "transitions": int(np.sum(y_test_tran))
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
    ),
}

f.saving_results(results, run_name)


# Visualizzazione dei grafici di training e validation loss e accuracy
history = training_log.history

epochs = range(1, len(history['loss']) + 1)

plt.figure(figsize=(12,5))

# -------- LOSS --------
plt.subplot(1,2,1)
plt.plot(epochs, history['loss'], label='Training Loss')
if 'val_loss' in history:
    plt.plot(epochs, history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training vs Validation Loss')
plt.legend()
plt.grid(True)

# -------- ACCURACY --------
plt.subplot(1,2,2)
plt.plot(epochs, history['accuracy'], label='Training Accuracy')
if 'val_accuracy' in history:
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


# ================= NO TRANSITIONS =================
mask_no_tran = y_test_tran >= percent   # finestre “pure”
mask_tran = y_test_tran < percent     # finestre di transizione

Y_test_clean = Y_test[mask_no_tran]
Y_pred_clean = Y_pred[mask_no_tran]

cm_clean = confusion_matrix(Y_test_clean, Y_pred_clean)

plt.figure(figsize=(8,6))
sns.heatmap(cm_clean, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.title('Confusion Matrix (NO TRANSITIONS)')
plt.xlabel('Predicted')
plt.ylabel('True')


# ================= ONLY TRANSITIONS =================

cm_tran_only = confusion_matrix(Y_test[mask_tran], Y_pred[mask_tran])

plt.figure(figsize=(8,6))
sns.heatmap(cm_tran_only, annot=True, fmt='d', cmap='Oranges', xticklabels=target_names, yticklabels=target_names)
plt.title('Confusion Matrix (ONLY TRANSITIONS)')
plt.xlabel('Predicted')
plt.ylabel('True')

# ================= TRANSITION vs ERROR =================

# 0 = no transition, 1 = transition
y_true_bin = mask_tran

# 0 = corretto, 1 = errore
y_pred_bin = (Y_pred != Y_test).astype(int)

cm_bin = confusion_matrix(y_true_bin, y_pred_bin)

plt.figure(figsize=(6,5))
sns.heatmap(cm_bin, annot=True, fmt='d', cmap='Reds', xticklabels=['Predizione Corretta', 'Predizione Errata'], yticklabels=['No Transition', 'Transition'])
plt.xlabel('Prediction correctness')
plt.ylabel('True Transition')
plt.title('Transition vs Error Matrix')
plt.show()

print("Classification Report witohut transitions:")
print(classification_report(Y_test_clean, Y_pred_clean, target_names=target_names, digits=4))
