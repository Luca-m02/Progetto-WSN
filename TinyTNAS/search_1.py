#DATA WINDOWING ########################################################################################
print("Windowing only sp data...")
windowed_data = {}
windowed_data_labels = {}
for key in sp_data_clean_dict:
    windowed_features, windowed_labels = f.windowing(sp_data_clean_dict[key], window_size=WINDOW_SIZE, window_shift=WINDOW_SHIFT, mapping=MAPPING)
    windowed_data[key] = np.array(windowed_features)
    windowed_data_labels[key] = np.array(windowed_labels)

##SPLIT TRAINING AND TESTING DATASETdict.fromkeys
pazienti = list(dict.fromkeys([key.split('_')[0] for key in windowed_data.keys()]))
train_subjects, test_subjects = train_test_split(pazienti, train_size=0.8, random_state=42)
print(f"Train subjects: {train_subjects}")
print(f"Test subjects: {test_subjects}")
X = np.array([])
Y = np.array([])
X_test = np.array([])
Y_test = np.array([])
THRESHOLD = 0.9
for key in windowed_data:
    subject = key.split('_')[0]

    if subject in train_subjects:
        # filtriamo finestre quasi pure
        filtered_features = []
        filtered_labels = []

        for feat, lab in zip(windowed_data[key], windowed_data_labels[key]):
            counts = np.bincount(lab)
            majority_class = np.argmax(counts)
            majority_ratio = counts[majority_class] / len(lab)

            if majority_ratio >= THRESHOLD:
                filtered_features.append(feat)
                filtered_labels.append(majority_class)

        filtered_features = np.array(filtered_features)
        filtered_labels = np.array(filtered_labels)

        if X.size == 0:
            X = filtered_features
            Y = filtered_labels
        else:
            X = np.concatenate((X, filtered_features), axis=0)
            Y = np.concatenate((Y, filtered_labels), axis=0)

    elif subject in test_subjects:
        # Applichiamo majority voting per la label della finestra
        filtered_features = []
        filtered_labels = []

        for feat, lab in zip(windowed_data[key], windowed_data_labels[key]):
            majority_class = np.bincount(lab).argmax()
            filtered_features.append(feat)
            filtered_labels.append(majority_class)

        filtered_features = np.array(filtered_features)
        filtered_labels = np.array(filtered_labels)

        if X_test.size == 0:
            X_test = filtered_features
            Y_test = filtered_labels
        else:
            X_test = np.concatenate((X_test, filtered_features), axis=0)
            Y_test = np.concatenate((Y_test, filtered_labels), axis=0)

print(f"Data splitting completed")
print(f"Training data shape: {X.shape}, {Y.shape}")
print(f"Testing data shape: {X_test.shape}, {Y_test.shape}")