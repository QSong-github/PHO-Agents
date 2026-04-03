import os
from typing import List

import pandas as pd
import numpy as np
from tqdm import tqdm
import itertools
import json

# test alone
# from datasets_info import *
# from hparams import mimic_config as config

from .datasets_info import *
# from ehr_agents.hparams import mimic_config as config


def get_data_from_files(data_url, outs_url, model, mode, patient_index, patient_id):
    y = None
    important_features = None
    total_y = None
    x = None
    raw_x = pd.read_pickle(os.path.join(data_url, f"{mode}_raw_x.pkl"))[patient_index]
    
    if os.path.exists(outs_url):
        outs = pd.read_pickle(outs_url)
        pids_src = list(itertools.chain.from_iterable(outs["pids"]))
        total_y = outs["preds"]
        pid_to_y = {pid: y for pid, y in zip(pids_src, total_y)} 
        y = pid_to_y.get(patient_id, None)
    else:
        print("Output file not found.")

    if os.path.exists(os.path.join(data_url, "dl_data", f"{model}_outcome_{mode}_features.pkl")):
        important_features = pd.read_pickle(os.path.join(data_url, "dl_data", f"{model}_outcome_{mode}_features.pkl"))[patient_index]
    else:
        print("Output file not found.")

    features = pd.read_pickle(os.path.join(data_url, "labtest_features.pkl"))
    lab_features = None
    note = None

    if os.path.exists(os.path.join(data_url, f"{mode}_record_time.pkl")):
        record_time = pd.read_pickle(os.path.join(data_url, f"{mode}_record_time.pkl"))[patient_index]
    else:
        record_time = None
    return x, raw_x, record_time, features, lab_features, note, total_y, y, important_features


def get_var_desc(var: float):
    if var > 0:
        return round(var * 100, 2)
    else:
        return round(-var * 100, 2)


def get_trend_desc(var: float):
    if var > 0:
        return "increased"
    else:
        return "decreased"


def get_recommended_trend_desc(var: float):
    if var > 0:
        return "decrease"
    else:
        return "increase"

def get_range_desc(key: str, var: float):
    if var < medical_standard[key][0]:
        return f"the value is lower than normal range by {round((medical_standard[key][0] - var) / medical_standard[key][0] * 100, 2)}%"
    elif var > medical_standard[key][1]:
        return f"the value is higher than normal range by {round((var - medical_standard[key][1]) / medical_standard[key][1] * 100, 2)}%"
    else:
        return "the value is within the normal range"


def get_mean_desc(var: str, mean: float):
    if var < mean:
        return f"{round((mean - var) / mean * 100, 0)}% lower"
    elif var > mean:
        return f"{round((var - mean) / mean * 100, 0)}% higher"


def get_death_desc(risk: float):
    if risk < 0.5:
        return "a low level"
    elif risk < 0.7:
        return "a high level"
    else:
        return "an extremely high level"


def get_distribution(data, values):
    arr = np.sort(np.array(values))
    index = np.searchsorted(arr, data, side='right')
    rank = index / len(arr) * 100
    if rank < 40:
        return "in the bottom 40%"
    elif rank < 70:
        return "in the middle 30%"
    else:
        return "in the top 30%"


def format_input_ehr(raw_x: np.array, features: List[str], lab_features: List[str] = None, record_time: List[List[str]] = None):
    ehr = ""
    for i, feature in enumerate(features):
        name = medical_name[feature] if feature in medical_name else feature
        ehr += f"- {name}: \"{', '.join(list(map(lambda x: str(round(x, 2)), raw_x[:, i])))}\". "
        ehr += f"Unit: {medical_unit[feature]}. " if feature in medical_unit else ""
        ehr += f"Reference range for healthy people: {medical_standard[feature][0]} {medical_unit[feature]} to {medical_standard[feature][1]} {medical_unit[feature]}." if feature in medical_standard else ""
        ehr += "\n"
    return ehr


class ContextBuilder:
    def __init__(self, dataset_name, task, model_name, mode):
        self.dataset_name = dataset_name
        self.dataset_dir = f"ehr_datasets/{dataset_name}/processed/fold_1"
        self.outs_dir = f"ehr_models/logs/test/{dataset_name}/{task}/{model_name}/fold_1-seed_0/{mode}_outs.pkl"
        self.task = task
        self.model_name = model_name
        self.mode = mode

    def generate_context(self, patient_index, patient_id, is_baseline=False):
        """Generate healthcare context for the patient.

        Args:
            patient_index (int): The index of the patient in the dataset.
            patient_id (str | int): The ID of the patient in the dataset.

        Returns:
            List[str]: The healthcare context for the patient.
        """
        basic_context = "Here is the patient's basic information:\n"
        basic_data = pd.read_pickle(os.path.join(self.dataset_dir, 'basic.pkl'))[patient_id]
        age = basic_data["Age"]
        if self.dataset_name == 'CKD':
            basic_context += f"This patient aged {age}, has been diagnosed with Chronic kidney disease (CKD).\n"
        elif self.dataset_name == 'ICI':
            gender = "male" if basic_data["Sex"] == 1 else "female"
            cancer_type = basic_data["CancerType"]
            basic_context += f"This {gender} patient, aged {age}, has been diagnosed with {cancer_type} cancer.\n"
        elif self.dataset_name == 'mimic-iv':
            gender = "male" if basic_data["Sex"] == 1 else "female"
            basic_context += f"This {gender} patient, aged {age}, is an patient in Intensive Care Unit (ICU).\n"
        else:
            raise ValueError(f"Invalid dataset name: {self.dataset_name}")

        _, raw_x, record_time, features, lab_features, note, total_y, y, important_features = get_data_from_files(self.dataset_dir, self.outs_dir, self.model_name, self.mode, patient_index, patient_id)

        if self.dataset_name == 'mimic-iv':
            raw_x = np.array(raw_x)[:, 5:]
        elif self.dataset_name == 'ICI':
            raw_x = np.array(raw_x)[:, 2:]
        elif self.dataset_name == 'CKD':
            raw_x = np.array(raw_x)[:, 1:]
        else:
            raise ValueError(f"Invalid dataset name: {self.dataset_name}")
        ehr_context = "Here is multivariate time-series electronic health record data of the patient, a structured collection of patient information comprising multiple clinical variables measured at various time points across multiple patient visits, represented as sequences of numerical values for each feature.\n" + format_input_ehr(raw_x, features, lab_features, record_time)

        if is_baseline:
            return basic_context + '\n' + ehr_context

        if self.dataset_name == 'mimic-iv':
            prediction = "mortality"
        elif self.dataset_name == 'ICI':
            prediction = "severe immune-related adverse event (irAE)"
        else: # CKD
            prediction = "acute kidney injury (AKI)"
        last_visit = f"The {prediction} prediction risk for the patient from {self.model_name} model is {round(float(y), 5)} out of 1.0. The risk is {get_distribution(y, total_y)} among all patients. Our model especially pays great attention to the following features:\n"

        if self.dataset_name == 'mimic-iv':
            stats_0 = pd.read_pickle(os.path.join(self.dataset_dir, 'survival.pkl'))
            stats_1 = pd.read_pickle(os.path.join(self.dataset_dir, 'dead.pkl'))
        else:
            stats_0 = pd.read_pickle(os.path.join(self.dataset_dir, 'control.pkl'))
            stats_1 = pd.read_pickle(os.path.join(self.dataset_dir, 'case.pkl'))
        for item in important_features:
            key, value = item
            mean_0 = stats_0[key]['50%']
            mean_1 = stats_1[key]['50%']
            key_name = medical_name[key] if key in medical_name else key
            key_unit = ' ' + medical_unit[key] if key in medical_unit else ''
            last_visit += f'{key_name}: with importance weight of {round(float(value["percent"]), 2)}% out of 1.0, pushing the prediction toward a {value["direction"]} risk. '
            
            if self.dataset_name == 'mimic-iv':
                group_0 = "survival"
                group_1 = "deceased"
            elif self.dataset_name == 'ICI':
                group_0 = "non-severe irAE"
                group_1 = "severe irAE"
            else: # CKD
                group_0 = "non-AKI"
                group_1 = "AKI"

            last_visit += f"The feature value is {round(value['value'], 2)}{key_unit}, which is {get_mean_desc(value['value'], mean_0)} than the median value of patients in the {group_0} group ({round(mean_0, 2)}{key_unit}), and {get_mean_desc(value['value'], mean_1)} than that of the {group_1} group ({round(mean_1, 2)}{key_unit})."

            if self.dataset_name in ['mimic-iv', 'ICI', 'CKD']:
                last_visit += f"The reference range for patients is {medical_standard_for_icu[key]}.\n" if key in medical_standard_for_icu else "\n"
            else:
                pass
        last_visit_context = last_visit + '\n'

        subcontext = basic_context + last_visit_context
        hcontext = basic_context + '\n' + ehr_context + '\n' + last_visit_context

        return basic_context, subcontext, hcontext
    

if __name__ == "__main__":
    saved_results = {}

    test_pids = pd.read_pickle(f"ehr_datasets/{config['ehr_dataset_name']}/processed/fold_1/{config['mode']}_pid.pkl")
    n = 4
    for patient_index, patient_id in tqdm(enumerate(test_pids), total=len(test_pids), desc=f"Processing patients in {config['ehr_dataset_name']} dataset {config['ehr_task']} task {config['mode']} mode"):
    # for patient_index, patient_id in tqdm(enumerate(test_pids[n:], start=n), total=len(test_pids), desc=f"Processing patients in {config['ehr_dataset_name']} dataset {config['ehr_task']} task {config['mode']} mode"):
        print(f"idex: {patient_index}, id: {patient_id}")
        if patient_index > n:
            break
  
        context_builder = ContextBuilder(dataset_name=config['ehr_dataset_name'], task=config['ehr_task'], model_name=config['ehr_model_names'][0], mode=config['mode'])
        basic_context, subcontext, healthcare_context = context_builder.generate_context(patient_index, patient_id)

        saved_results[patient_id] = healthcare_context
        with open("patient_info.json", "w", encoding="utf-8") as f:
            json.dump(saved_results, f, indent=4, ensure_ascii=False)

        print(f"Basic Info:\n {basic_context}")
        print(f"Subcontext:\n {subcontext}")
        print(f"Healthcare Context:\n {healthcare_context}")
