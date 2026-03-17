import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import json
import pandas as pd
import os
import shutil
import seaborn as sns
#os.chdir("TinyTNAS")

from TinyTNAS import TinyTNAS
from keras.callbacks import ModelCheckpoint, EarlyStopping, LearningRateScheduler, ReduceLROnPlateau
from ModelBank import *
from sklearn.metrics import classification_report, confusion_matrix
from dataset.utils import data_loading as dl


path = os.path.join("TinyTNAS", "dataset", "DATA")
set_data_acc = dl.load_data(path=path)

window_size = 50
window_shift = 25
X = np.array([])
Y = np.array([])
X_test = np.array([])
Y_test = np.array([])
mapping = {'SEATED': 0, 'STANDING_UP': 1, 'WALKING': 2, 'TURNING': 3, 'SITTING_DOWN': 4}

for key in set_data_acc:
    if 'sp' in key:
        if '20' in key or '21' in key or '22' in key or '23' in key:
            data = set_data_acc[key]
            features = data.iloc[1:, :-2].values
            labels = np.array([mapping[label] for label in data.iloc[1:, -1].values])  # Convert labels to integers
            num_samples = len(features)
            num_windows = (num_samples - window_size) // window_shift + 1
            windowed_features = np.array([features[i*window_shift : i*window_shift + window_size] for i in range(num_windows)])
            windowed_labels = np.array([labels[i*window_shift : i*window_shift + window_size] for i in range(num_windows)])
            windowed_labels = np.array([np.bincount(window).argmax() for window in windowed_labels])  # Majority voting for labels
            if X_test.size == 0:
                X_test = windowed_features
                Y_test = windowed_labels
            else:
                X_test = np.concatenate((X_test, windowed_features), axis=0)
                Y_test = np.concatenate((Y_test, windowed_labels), axis=0)
        else:
            data = set_data_acc[key]
            features = data.iloc[1:, :-2].values
            labels = np.array([mapping[label] for label in data.iloc[1:, -1].values])  # Convert labels to integers
            num_samples = len(features)
            num_windows = (num_samples - window_size) // window_shift + 1
            windowed_features = np.array([features[i*window_shift : i*window_shift + window_size] for i in range(num_windows)])
            windowed_labels = np.array([labels[i*window_shift : i*window_shift + window_size] for i in range(num_windows)])
            windowed_labels = np.array([np.bincount(window).argmax() for window in windowed_labels])  # Majority voting for labels
            if X.size == 0:
                X = windowed_features
                Y = windowed_labels
            else:
                X = np.concatenate((X, windowed_features), axis=0)
                Y = np.concatenate((Y, windowed_labels), axis=0)

print (f"Training data shape: {X.shape}, Training labels shape: {Y.shape}")
print (f"Testing data shape: {X_test.shape}, Testing labels shape: {Y_test.shape}")
input("Data loading is completed. Press Enter to continue...")

# DATASET ##############################################################################################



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


algo = TinyTNAS(train_ds=train_ds,val_ds=val_ds,input_shape = input_shape,
                num_class = num_class,learning_rate = learning_rate, constraints_specs= constraints_specs)

start_time_sec = datetime.now()

# Perform Neural Architecture Search ---
# The algo.search method explores various neural network architectures with the following parameters and suggest the best among them:
# - epochs: Number of epochs to train each candidate architecture. More epochs generally lead to better-trained models.
# - search_time_minute: The maximum duration (in minutes) allowed for the search process. The algorithm will attempt to find the best architecture within this time frame.


results = algo.search(epochs=15,  lossf = lossf , search_time_minute=2)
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

training_log = best_model.fit(X, Y, validation_data=val_ds, epochs=500, batch_size=batch_size, callbacks=callbacks_list, verbose=1)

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

# Visualizzazione della matrice di confusione
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Confusion Matrix')
plt.show()