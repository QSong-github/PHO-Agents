import json
import os
from tqdm import tqdm

from ehr_agents.hparams import mimic_config as config
from baselines.agent import LLMAgent
from ehr_agents.runner_utils import *

baseline_type="zeroshot" #"zeroshot", "fewshot", "sc"

print(config)

doctor_agent = LLMAgent(config,dataset_name=config["ehr_dataset_name"], ehr_model_name=config['ehr_model_names'][0], mode=config["mode"], llm_name=config["llm_name"])

result_json = {}
                    
test_pids, test_y = load_data(config)

save_dir = f"./baseline_response/{config['ehr_dataset_name']}_{config['mode']}_{config['llm_name']}/{baseline_type}"
os.makedirs(save_dir, exist_ok=True)

for patient_index, patient_id in tqdm(enumerate(test_pids), total=len(test_pids), desc=f"Processing patients in {config['ehr_dataset_name']} dataset"):
    # if patient_index > 0:
    #     break
    
    print(f"Idx: {patient_index}, PatientID: {patient_id}")

    sub_save_dir = f"{save_dir}/{patient_index}_pid{patient_id}"
    logits_path = os.path.join(sub_save_dir, "logits_json.json")
    if os.path.exists(logits_path):
        continue

    os.makedirs(sub_save_dir, exist_ok=True)
    print(f"PatientID: {patient_id}")
    
    analysis = []
    response, health_context = doctor_agent.single_llm_analysis(patient_index, patient_id, f"{sub_save_dir}/doctor_userprompt.txt",type=baseline_type)
    json.dump(response, open(f"{sub_save_dir}/doctor_analysis.json", "w"))
    json.dump(health_context, open(f"{sub_save_dir}/basic_context.json", "w"))
    result_json[patient_id] = response

    logits = {}
    logits['predicted_result'] = float(response['logits'])
    logits['ground_truth'] = test_y[patient_index][0][0]
    json.dump(logits, open(logits_path, "w"))
        
json.dump(result_json, open(f"{save_dir}/result.json", "w"))

print(doctor_agent.get_error_pids())

print(len(result_json), "patients have been processed.")