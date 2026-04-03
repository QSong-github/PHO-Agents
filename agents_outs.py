import os
import re
import json
import glob
import pickle
import torch
import pandas as pd
import numpy as np
import itertools
from ehr_agents.metrics_utils import run_bootstrap
from ehr_agents.hparams import mimic_config as config


def extract_index(path):
    folder_name = os.path.basename(os.path.dirname(path))
    match = re.match(r"(\d+)_pid", folder_name)
    return int(match.group(1)) if match else float('inf')

def get_agent_outs(source_pkl, input_dir, output_dir, dataset_name, is_baseline=False):
    with open(source_pkl, "rb") as f:
        data = pickle.load(f)
    pids_src = data["pids"]
    labels_src = data["labels"]
    models_src = data["preds"]

    print("Pids: ", len(pids_src))
    print("Labels: ", len(labels_src))
    print("EHR Model logits: ", len(models_src))

    if isinstance(pids_src[0], (list, tuple)):
        pids_src = list(itertools.chain.from_iterable(pids_src))
        print(f"✅ pids_src expands into a one-dimensional list with length = {len(pids_src)}")
    if isinstance(labels_src, np.ndarray):
        labels_src = labels_src.tolist()

    if dataset_name == "mimic-iv":
        pid_to_label = {pid: label for pid, label in zip(pids_src, labels_src)}
        pid_to_model = {pid: model for pid, model in zip(pids_src, models_src)}
    else: # ICI, CKD
        pid_to_label = {str(pid): label for pid, label in zip(pids_src, labels_src)} 
        pid_to_model = {str(pid): model for pid, model in zip(pids_src, models_src)}

    pids, final_logits, ground_truths, model_logits = [], [], [], []
    if is_baseline:
        paths = glob.glob(os.path.join(input_dir, "*_pid*/logits_json.json"))
    else:
        paths = glob.glob(os.path.join(input_dir, "*_pid*/leader_logits_json.json"))
    paths = sorted(paths, key=extract_index)
    for json_path in paths:
        try:
            pid = os.path.basename(os.path.dirname(json_path)).split("pid")[-1]
            if dataset_name == "mimic-iv":
                pid = float(pid)

            with open(json_path, "r") as f:
                content = json.load(f)  

            if is_baseline:
                final_logit = content.get('predicted_result', None)
                ground_truth = pid_to_label.get(pid, None)
                #ground_truth = content.get('ground_truth', None)
            else:
                final_logit = content.get('final_prob', None)
                ground_truth = pid_to_label.get(pid, None)
            
            model_logit = pid_to_model.get(pid, None)
            print(f"{pid}, {final_logit}, {ground_truth}, {model_logit}")

            pids.append(pid)
            final_logits.append(final_logit)
            ground_truths.append(ground_truth)
            model_logits.append(model_logit)
        
        except Exception as e:
            print(f"⚠️ Error reading {json_path}: {e}")
    print(f"A total of {len(pids)} records were collected!")

    # verify agents outs length
    set_agents = set(pids)
    set_model = set(pids_src)
    print("len:", len(set_agents), len(set_model))
    missing_in_model = set_agents - set_model
    missing_in_agents = set_model - set_agents
    print(f"✅ Number of samples in agents but not in ehr model: {len(missing_in_model)}")
    print(f"✅ Number of samples in ehr model but not in agents: {len(missing_in_agents)}")
    print("🔸 missing_in_model sample:", list(missing_in_model))
    print("🔸 extra_in_model sample:", list(missing_in_agents))

    new_data = {
        "pids": pids,
        "preds": final_logits,
        "labels": ground_truths,
        "model": model_logits
    }
    with open(output_dir, "wb") as f:
        pickle.dump(new_data, f)
    print(f"agents_outs.pkl has saved in: {output_dir}")


def get_metrics(model_outs_pkl, agents_outs_pkl):
    load_dirs = {
        f"{config['ehr_model_names'][0]}": model_outs_pkl,
        "Agent(s)": agents_outs_pkl,
    }
    performance_table = {'dataset': [], 'task': [], 'mode': [], 'method': [], 'auprc': [], 'auroc': [], 'minpse': [], 'accuracy': [], 'f1': []}

    for key, load_dir in load_dirs.items():
        with open(load_dir, "rb") as f:
            outs = pickle.load(f)
        preds = torch.tensor(outs['preds'])
        labels = torch.tensor(outs['labels'])

        metrics = run_bootstrap(preds, labels)
        metrics = {k: f"{v['mean']*100:.2f} ± {v['std']*100:.2f}" for k, v in metrics.items()}

        performance_table['dataset'].append(config['ehr_dataset_name'])
        performance_table['task'].append(config['ehr_task'])
        performance_table['mode'].append(config['mode'])
        performance_table['method'].append(key)
        for k, v in metrics.items():
            performance_table[k].append(v)
    print(pd.DataFrame(performance_table))


def main():
    dataset_name = config['ehr_dataset_name']
    #baseline_type="confidence" #"zeroshot", "fewshot", "sc", "debate", "specialist", "confidence"
    
    input_dir = f"response/{config['ehr_dataset_name']}_{config['ehr_task']}_{config['mode']}_{'_'.join(config['ehr_model_names'])}_{config['llm_name']}_{'_'.join(config['corpus_name'])}"
    #input_dir = f"baseline_response/{config['ehr_dataset_name']}_{config['mode']}_{config['llm_name']}/{baseline_type}"
    # ablation: only one agent
    #input_dir = f"response/{config['ehr_dataset_name']}_one_agent/{config['ehr_dataset_name']}_{config['ehr_task']}_{config['mode']}_{'_'.join(config['ehr_model_names'])}_{config['llm_name']}_{'_'.join(config['corpus_name'])}"

    output_dir = f"{input_dir}/agent_logits_outs.pkl"
    source_pkl = f"ehr_models/logs/test/{config['ehr_dataset_name']}/{config['ehr_task']}/{'_'.join(config['ehr_model_names'])}/fold_1-seed_0/{config['mode']}_outs.pkl"
    get_agent_outs(source_pkl, input_dir, output_dir, dataset_name)

    # baseline
    #get_agent_outs(source_pkl, input_dir, output_dir, dataset_name, is_baseline=True)
    #print(f"Processing dataset: {dataset_name} with baseline type: {baseline_type}")
    
    get_metrics(source_pkl, output_dir) 
 


if __name__ == "__main__":
    main()
    


