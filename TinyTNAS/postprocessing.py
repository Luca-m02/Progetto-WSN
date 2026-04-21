import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import json
import pandas as pd
import os
import shutil
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from dataset.utils import data_loading as dl
from tensorflow.keras.models import load_model
import functions as f

percent = 0.51 #analizza le prestazioni del modello considerando finestre meno pure della soglia come finestre di transizione, e finestre piu pure della soglia come finestre "pure", per valutare le prestazioni del modello su queste due categorie di finestre, e capire se il modello ha difficolta a classificare le finestre di transizione rispetto a quelle pure
cartella = "windowed_data"

# Caricare metadati
with open(os.path.join(cartella, "metadata.json"), "r") as met:
    metadata = json.load(met)

# Soggetti e info preprocessing
train_subjects = metadata["train_subjects"]
val_subjects = metadata["val_subjects"]
test_subjects = metadata["test_subjects"]
standardize = metadata["standardized"]
scaling = metadata["scaling"]
WINDOW_SIZE = metadata["window_size"]
WINDOW_SHIFT = metadata["window_shift"]

# Caricare i dati di test
X_test = np.load(f"{cartella}/test/X_test.npy")
Y_test = np.load(f"{cartella}/test/Y_test.npy")
Y_test_purity = np.load(f"{cartella}/test/Y_test_purity.npy")

###################### CONFUSION MATRIX AND CLASSIFICATION REPORT #############################

best_model = load_model("bestmodel.h5")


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
        "X": metadata["train_shape"]["X"],
        "Y": metadata["train_shape"]["Y"],
        "transitions": metadata["train_shape"]["Y_transition"]
    },
    "val_data_shape": None if metadata["val_shape"] is None else {
    "X": metadata["val_shape"]["X"],
    "Y": metadata["val_shape"]["Y"],
    "transitions": metadata["val_shape"]["Y_transition"]
    },
    "testing_data_shape": {
       "X": metadata["test_shape"]["X"],
        "Y": metadata["test_shape"]["Y"],
        "transitions": metadata["test_shape"]["Y_transition"]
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


# ================= NO TRANSITIONS =================
mask_no_tran = Y_test_purity >= percent   # finestre “pure”
mask_tran = Y_test_purity < percent     # finestre di transizione

Y_test_clean = Y_test[mask_no_tran]
Y_pred_clean = Y_pred[mask_no_tran]

cm_clean = confusion_matrix(Y_test_clean, Y_pred_clean)

# ================= ONLY TRANSITIONS =================

cm_tran_only = confusion_matrix(Y_test[mask_tran], Y_pred[mask_tran])

# ================= TRANSITION vs ERROR =================

# 0 = no transition, 1 = transition
y_true_bin = mask_tran

# 0 = corretto, 1 = errore
y_pred_bin = (Y_pred != Y_test).astype(int)

cm_bin = confusion_matrix(y_true_bin, y_pred_bin)

print("Classification Report WITHOUT TRANSITIONS:")
print(classification_report(Y_test_clean, Y_pred_clean, target_names=target_names, digits=4))

# Visualizzazione della matrice di confusione
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Confusion Matrix')

plt.figure(figsize=(6,5))
sns.heatmap(cm_bin, annot=True, fmt='d', cmap='Reds', xticklabels=['Predizione Corretta', 'Predizione Errata'], yticklabels=['No Transition', 'Transition'])
plt.xlabel('Prediction correctness')
plt.ylabel('True Transition')
plt.title('Transition vs Error Matrix')

plt.figure(figsize=(8,6))
sns.heatmap(cm_tran_only, annot=True, fmt='d', cmap='Oranges', xticklabels=target_names, yticklabels=target_names)
plt.title('Confusion Matrix (ONLY TRANSITIONS)')
plt.xlabel('Predicted')
plt.ylabel('True')

plt.figure(figsize=(8,6))
sns.heatmap(cm_clean, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.title('Confusion Matrix (NO TRANSITIONS)')
plt.xlabel('Predicted')
plt.ylabel('True')

plt.show()