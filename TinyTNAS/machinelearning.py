import os
import random
import numpy as np
from ModelBank import *
SEED = 42

os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
import matplotlib.pyplot as plt
from datetime import datetime
import json
import pandas as pd
import shutil
import seaborn as sns
from TinyTNAS import TinyTNAS
from keras.callbacks import ModelCheckpoint, EarlyStopping, LearningRateScheduler, ReduceLROnPlateau

from sklearn.metrics import classification_report, confusion_matrix
from dataset.utils import data_loading as dl
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import functions as f
from sklearn.utils import class_weight
import tensorflow as tf
from tensorflow.keras.utils import set_random_seed
set_random_seed(SEED)
tf.random.set_seed(SEED)

soglia = 0 #scarto tutte le finestre meno pure di questa soglia ed addestro solo su quelle piu "pure", 0 per non scartare nulla
ricerca = False #False per non effettuare la ricerca tramite TinyTNAS continuare con i k e c inseriti manualmente
myK = 56
myC = 0
# Cartella principale
cartella = "windowed_data"

# Caricare metadati
with open(os.path.join(cartella, "metadata.json"), "r") as met:
    metadata = json.load(met)

val_subjects = metadata["val_subjects"]

# Caricare i dati di train
X_train = np.load(f"{cartella}/train/X_train.npy")
Y_train = np.load(f"{cartella}/train/Y_train.npy")
Y_train_purity = np.load(f"{cartella}/train/Y_train_purity.npy")

# Maschera: True solo per finestre abbastanza pure
mask = Y_train_purity >= soglia

# Applica il filtro
X_train_clean = X_train[mask]
Y_train_clean = Y_train[mask]

print(f"Finestre totali: {len(Y_train)}")
print(f"Finestre dopo filtro: {len(Y_train_clean)}")
print(f"Percentuale mantenuta: {len(Y_train_clean)/len(Y_train):.2%}")

X_train = X_train_clean
Y_train = Y_train_clean

# Caricare i dati di validation
if val_subjects is not None:
    X_val = np.load(f"{cartella}/val/X_val.npy")
    Y_val = np.load(f"{cartella}/val/Y_val.npy")
    Y_val_purity = np.load(f"{cartella}/val/Y_val_purity.npy")
    mask = Y_val_purity >= soglia
    X_val_clean = X_val[mask]
    Y_val_clean = Y_val[mask]

    print(f"Finestre totali: {len(Y_val)}")
    print(f"Finestre dopo filtro: {len(Y_val_clean)}")
    print(f"Percentuale mantenuta: {len(Y_val_clean)/len(Y_val):.2%}")

    X_val = X_val_clean
    Y_val = Y_val_clean


###################### CALCOLO DEI PESI DELLE CLASSI PER GESTIRE LO SBILANCIAMENTO #############################

# Calcolo dei pesi inversamente proporzionali alla frequenza applicando esplicitamente la formula: wi​ = N / (K * ni) dove:
# - N è il numero totale di campioni nel dataset.
# - K è il numero totale di classi.
# - ni è il numero di campioni appartenenti alla classe i-esima.

# conteggio campioni per classe
classes, counts = np.unique(Y_train, return_counts=True)

N = len(Y_train)        # numero totale campioni
K = len(classes)  # numero classi

# calcolo pesi inversamente proporzionali
class_weights = {}

for i, n_i in zip(classes, counts):
    class_weights[i] = (N / (K * n_i))

print("Class weights:", class_weights)

#input("Data loading and preprocessing is completed. Press Enter to continue...")
# Time bound Hardware Aware Neural Architecture Serach ################################################## 

# Creating a instance of TinyTNAS and Neural Architecture Searching ---

# -  train_ds : training dataset as (X,Y)
# -  val_ds   : validation dataset as (X,Y)
# - input_shape : input shape of the features
# - num_class   : number of classes
# - learning_rate : learning rate for the optimization
# - constraints_specs : hardware constarins for  ram, flash and mac


batch_size=32
input_shape = (X_train.shape[1:])
learning_rate = 0.001

train_ds = (X_train,Y_train)
if val_subjects is not None:
    val_ds = (X_val,Y_val)
else:
    val_ds = None 

num_class = 5
# Set lossf based on the format of your target labels:
# - If your target labels are one-hot encoded, use lossf = 1 for categorical crossentropy.
# - If your target labels are integers (i.e., class indices), use lossf = 0 for sparse categorical crossentropy.
lossf = 0

if ricerca:
    constraints_specs= {"ram"   : 1024*128,    # 'ram' in bytes
                        "flash" : 1024*1024,    # 'flash' in bytes
                        "macc"  : 80000*1000 } #80000*1000


    algo = TinyTNAS(train_ds=train_ds,val_ds=val_ds,input_shape = input_shape,
                num_class = num_class,learning_rate = learning_rate, constraints_specs= constraints_specs)

    start_time_sec = datetime.now()

# Perform Neural Architecture Search ---
# The algo.search method explores various neural network architectures with the following parameters and suggest the best among them:
# - epochs: Number of epochs to train each candidate architecture. More epochs generally lead to better-trained models.
# - search_time_minute: The maximum duration (in minutes) allowed for the search process. The algorithm will attempt to find the best architecture within this time frame.

#results = algo.search(epochs=15,  lossf = lossf , search_time_minute=7, class_weight=class_weights)

    results = algo.search(epochs=15,  lossf = lossf , search_time_minute=15, class_weight=class_weights)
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
else:
    best_k = myK
    best_c = myC

#Full Training with the Best Architecture #########################################################

# After executing the algorithm, the best model identified will be trained with sufficient epochs
# to maximize its generalization capabilities.

file_path = "bestmodel.h5"

if val_subjects is not None:
    checkpoint = ModelCheckpoint(file_path, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
    early = EarlyStopping(monitor="val_accuracy", mode="max", patience=10, verbose=1)
    redonplat = ReduceLROnPlateau(monitor="val_accuracy", mode="max", patience=5, verbose=2)
    callbacks_list = [checkpoint, early, redonplat]  # early


best_model,_,_,_ = BuildModelwithSpecs(k=best_k,c=best_c,num_class = num_class , ds = train_ds ,  input_shape = input_shape,learning_rate = learning_rate , lossf=lossf)
print(best_model)

#################### Codice commentato come descritto da mail ##########################
#max_val_Acc = ModelTraning(best_model,train_ds,val_ds , epochs = 500)
#print(max_val_Acc)
if val_subjects is not None:
   training_log = best_model.fit(X_train, Y_train, validation_data=val_ds, epochs=500, batch_size=batch_size, callbacks=callbacks_list,class_weight=class_weights, verbose=1)
else:
    training_log = best_model.fit(X_train, Y_train, epochs=100, batch_size=batch_size,class_weight=class_weights, verbose=1)

best_model.save("bestmodel.h5")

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
plt.title('Training Loss')
plt.legend()
plt.grid(True)

# -------- ACCURACY --------
plt.subplot(1,2,2)
plt.plot(epochs, history['accuracy'], label='Training Accuracy')
if 'val_accuracy' in history:
    plt.plot(epochs, history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

print("Numero di epoche eseguite:", len(history['loss']))
