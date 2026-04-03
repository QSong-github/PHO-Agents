import json
import os
from tqdm import tqdm

from ehr_agents.hparams import mimic_config as config
from ehr_agents.runner_utils import *
from baselines.agent import LLMAgent, SimpleCollaboration

single_type="zeroshot"
collaboration_type="debate"  #"debate", "specialist", "confidence"

print(config)

doctor_agents = [LLMAgent(config,dataset_name=config["ehr_dataset_name"], ehr_model_name=config['ehr_model_names'][0], mode=config["mode"], llm_name=config["llm_name"]) for i in range(2)]

meta_agent = LLMAgent(config,dataset_name=config["ehr_dataset_name"], ehr_model_name=config['ehr_model_names'][0], mode=config["mode"], llm_name=config["llm_name"])

print("load doctor agents over")

result_json = {}

test_pids, test_y = load_data(config)

save_dir = f"./baseline_response/{config['ehr_dataset_name']}_{config['mode']}_{config['llm_name']}/{collaboration_type}"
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
    print('PatientID:', patient_id)

    analysis = []
    analysis_result = {"reasons":[],'logits':[]}

    for i, doctor_agent in enumerate(doctor_agents):
        response, basic_context = doctor_agent.single_llm_analysis(patient_index, patient_id,  f"{sub_save_dir}/doctor{i}_userprompt.txt",type=single_type)
        json.dump(response, open(f"{sub_save_dir}/doctor{i}_analysis.json", "w"))
        analysis.append(response["reason"])
        analysis_result["reasons"].append(response["reason"])
        analysis_result["logits"].append(response["logits"])

    # print(sub_save_dir)
    # print(f"{sub_save_dir}/doctor_analysis.json")

    json.dump(analysis_result, open(f"{sub_save_dir}/doctor_analysis.json", "w"))
    json.dump(basic_context, open(f"{sub_save_dir}/basic_context.json", "w"))

    collaboration = SimpleCollaboration(doctor_agents, meta_agent, analysis, sub_save_dir, doctor_num=2, max_round=2,type=collaboration_type)
    current_report, _ = collaboration.collaborate()
    json.dump({"final_report": current_report}, open(f"{sub_save_dir}/final_summary.json", "w"))
    
    result_json[patient_id] = current_report
    
    logits = {}
    logits['predicted_result'] = float(current_report['logits'])
    logits['ground_truth'] = test_y[patient_index][0][0]
    json.dump(logits, open(f"{sub_save_dir}/logits_json.json", "w"))
        
json.dump(result_json, open(f"{save_dir}/result.json", "w"))

error_pids = []
for doctor_agent in doctor_agents:
    error_pids.append(doctor_agent.get_error_pids())

error_pids = list(set(error_pids))
print("Error:", error_pids)
print(len(result_json), "patients have been processed.")