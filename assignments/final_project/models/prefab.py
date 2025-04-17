import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor

# Feature options (with specific allowed values for certain features)
top20_features_options = {
    "NP2TRMR_OL": [0, 2, 4],  # Custom allowed values: 0, 2, 4
    "NP2DRES_OL": [0, 2, 4],  # Custom allowed values: 0, 2, 4
    "NP2HWRT_OL": [0, 2, 4],  # Custom allowed values: 0, 2, 4
    "ARMLGSHK_OL": [0, 1, 2],  # Options: 0, 1, 2
    "VOICSFTR_OL": [0, 1, 2],  # Options: 0, 1, 2
    "WRTSMLR_OL": [0, 1, 2],  # Options: 0, 1, 2
    "SHUFFLE_OL": [0, 1, 2],  # Options: 0, 1, 2
    "NP2SPCH_OL": [0, 2, 4],  # Options: 0, 1, 2, 3, 4
    "NP2FREZ_OL": [0, 2, 4],  # Options: 0, 1, 2, 3, 4
    "MVSLOW_OL": [0, 1, 2],  # Options: 0, 1, 2
    "NP2WALK_OL": [0, 2, 4],  # Custom allowed values: 0, 2, 4
    "DFCLTYTYPE_OL": [0, 1, 2],  # Options: 0, 1, 2
    "LSSXPRSS_OL": [0, 1, 2],  # Options: 0, 1, 2
    "AGE": [25, 35, 45, 55, 65, 75, 85, 95],  # Options: 20, 30, 40, ..., 100
    "POORBAL_OL": [0, 1, 2],  # Options: 0, 1, 2
    "NP2EAT_OL": [0, 2, 4],  # Options: 0, 1, 2, 3, 4
    "NP2TURN_OL": [0, 2, 4],  # Options: 0, 1, 2, 3, 4
    "NP2HOBB_OL": [0, 2, 4],  # Options: 0, 1, 2, 3, 4
    "NP1FATG_OL": [0, 2, 4],  # Options: 0, 1, 2, 3, 4
    "SEX_OL": [0, 1],  # Options: 0, 1
}


# Function to generate all combinations of feature values
def generate_combinations():
    feature_names = top20_features_options.keys()
    feature_values = [top20_features_options[feature] for feature in feature_names]
    return list(itertools.product(*feature_values))


# Function to predict for each combination and save them into JSON
def predict_for_combination(combination, age, sex):
    feature_dict = dict(zip(top20_features_options.keys(), combination))
    feature_dict["AGE"] = age
    feature_dict["SEX_OL"] = sex

    # Assuming loaded_pickle_model is your trained model and it accepts this dictionary:
    input_features = [
        feature_dict[feature] for feature in top20_features_options.keys()
    ]

    # Predict using the loaded model
    prediction = loaded_pickle_model.predict([input_features])[
        0
    ]  # Model prediction for this combination

    return {"features": feature_dict, "prediction": prediction}


# Function to process and save predictions in batches
def process_and_save_predictions(age, sex, batch_size=100):
    all_combinations = generate_combinations()
    batch_predictions = []

    # Process combinations in batches
    for i in range(0, len(all_combinations), batch_size):
        batch = all_combinations[i : i + batch_size]
        with ProcessPoolExecutor() as executor:
            results = list(
                executor.map(
                    lambda comb: predict_for_combination(comb, age, sex), batch
                )
            )

        batch_predictions.extend(results)

        # Save the current batch to a file
        file_name = f"predictions_age_{age}_sex_{sex}_batch_{i // batch_size}.json"
        with open(file_name, "w") as file:
            json.dump(batch_predictions, file)
        print(f"Batch {i // batch_size} predictions saved to {file_name}")
        batch_predictions.clear()


# Main function to save predictions for all age and sex combinations
def save_predictions():
    for age in range(25, 96, 10):  # Age from 20 to 100, increasing by 10
        for sex in [0, 1]:  # SEX_OL has two options: 0 and 1
            print(f"Processing predictions for AGE={age} and SEX_OL={sex}...")
            process_and_save_predictions(age, sex)


# Run the process
# save_predictions()

AGE = [25, 35, 45, 55, 65, 75, 85, 95]
SEX = [0, 1]
age = AGE[0]
sex = SEX[0]
print(f"Processing predictions for AGE={age} and SEX_OL={sex}...")
process_and_save_predictions(age, sex)
