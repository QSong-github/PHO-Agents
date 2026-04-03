mimic_config = {
    "retriever_name" : "MedCPT",
    "corpus_name" : ["PubMed", "MSD"],
    "llm_name" : "llama-3.3-70b-instruct",
    "ehr_dataset_name" : 'mimic-iv',
    "ehr_task": "outcome",
    "ehr_dataset_dir" : 'ehr_datasets/mimic-iv/processed/fold_1',
    "ehr_model_names" : ['RETAIN'], 
    "seeds": [0, 0, 0],
    "doctor_num" : 2,
    "max_round" : 3,
    "mode": "test"
}

ICI_config = {
    "retriever_name" : "MedCPT",
    "corpus_name" : ["PubMed", "Protocol_irAE"],
    "llm_name" : "llama-3.3-70b-instruct",
    "ehr_dataset_name" : 'ICI',
    "ehr_task": "outcome",
    "ehr_dataset_dir" : 'ehr_datasets/ICI/processed/fold_1',
    "ehr_model_names" : ['RETAIN'], 
    "seeds": [0, 0, 0],
    "doctor_num" : 2, 
    "max_round" : 3,
    "mode": "test"
}

CKD_config = {
    "retriever_name" : "MedCPT",
    "corpus_name" : ["Protocol_AKI", "MSD"],
    "llm_name" : "llama-3.3-70b-instruct",
    "ehr_dataset_name" : 'CKD',
    "ehr_task": "outcome",
    "ehr_dataset_dir" : 'ehr_datasets/CKD/processed/fold_1',
    "ehr_model_names" : ['RETAIN'], 
    "seeds": [0, 0, 0],
    "doctor_num" : 2,
    "max_round" : 3,
    "mode": "test"
}

mimic_config_v = {
    "retriever_name" : "MedCPT",
    "corpus_name" : ["PubMed", "MSD"], 
    "llm_name" : "llama-3.3-70b-instruct",
    "ehr_dataset_name" : 'mimic-iv',
    "ehr_task": "outcome",
    "ehr_dataset_dir" : 'ehr_datasets/mimic-iv/processed/fold_1',
    "ehr_model_names" : ['RETAIN'], 
    "seeds": [0, 0, 0],
    "doctor_num" : 2,
    "max_round" : 3,
    "mode": "val"
}

ICI_config_v = {
    "retriever_name" : "MedCPT",
    "corpus_name" : ["PubMed", "Protocol_irAE"], 
    "llm_name" : "llama-3.3-70b-instruct",
    "ehr_dataset_name" : 'ICI',
    "ehr_task": "outcome",
    "ehr_dataset_dir" : 'ehr_datasets/ICI/processed/fold_1',
    "ehr_model_names" : ['RETAIN'], 
    "seeds": [0, 0, 0],
    "doctor_num" : 2,
    "max_round" : 3,
    "mode": "val"
}

CKD_config_v = {
    "retriever_name" : "MedCPT",
    "corpus_name" : ["Protocol_AKI", "MSD"],
    "llm_name" : "llama-3.3-70b-instruct",
    "ehr_dataset_name" : 'CKD',
    "ehr_task": "outcome",
    "ehr_dataset_dir" : 'ehr_datasets/CKD/processed/fold_1',
    "ehr_model_names" : ['RETAIN'], 
    "seeds": [0, 0, 0],
    "doctor_num" : 2,
    "max_round" : 3,
    "mode": "val"
}