import os

import pandas as pd
import shap
import torch
import numpy as np

from dataset_loader.datamodule import EhrDataModule
from pipelines.pipeline import Pipeline
from configs.hparams import hparams

shap.initjs()
torch.set_grad_enabled(True)
BATCH_SIZE = 2048

def get_background_and_shap_variables(config):
    dm = EhrDataModule(f'../ehr_datasets/{config["dataset"]}/processed/fold_{config["fold"]}', batch_size=BATCH_SIZE, test_mode=config["mode"])
    x_bg, y_bg, lens_bg, pid_bg = (next(iter(dm.train_dataloader())))
    # only use the last visit to calculate the feature importance, and the shape is (batch_size, input_dim)
    if config["dataset"] == 'mimic-iv':
        x_bg = np.array([
            x_bg[i, lens_bg[i]-1, :].detach().cpu().numpy()
            for i in range(x_bg.shape[0])
        ])
        x_shap, y_shap, lens_shap, pid_shap = (next(iter(dm.test_dataloader())))
        x_shap = np.array([
            x_shap[i, lens_shap[i]-1, :].detach().cpu().numpy()
            for i in range(x_shap.shape[0])
        ])
    else:
        x_bg = x_bg[:, -1, :].detach().cpu().numpy()
        x_shap, y_shap, lens_shap, pid_shap = (next(iter(dm.test_dataloader())))
        x_shap = x_shap[:, -1, :].detach().cpu().numpy()
    return x_bg, x_shap


def get_checkpoint_filename(ckpt_dir: str):
    filenames = [f for f in os.listdir(ckpt_dir) if f.endswith(".ckpt")]
    if len(filenames) == 1:
        filename = filenames[0]
    else:
        filenames.remove("best.ckpt") if "best.ckpt" in filenames else None
        filename = list(sorted(filenames, key=lambda x: int(x.split('-')[-1].split('.')[0][1:])))[-1]
    return filename


def get_feature_importance(config, x_bg, x_shap):
    # checkpoint
    ckpt_dir = f'./logs/train/{config["dataset"]}/{config["task"]}/{config["model"]}-fold{config["fold"]}-seed{config["seed"]}/checkpoints'
    filename = get_checkpoint_filename(ckpt_dir)
    ckpt_path = f'{ckpt_dir}/{filename}'

    pipeline = Pipeline.load_from_checkpoint(ckpt_path, map_location="cuda:0", config=config)

    def predict(x):
        output = pipeline.predict(x)
        return output

    if config["dataset"] == 'mimic-iv':
        x_bg_kmeans = shap.kmeans(x_bg, k=32).data
    elif config["dataset"] == 'cancer':
        print(f"There is {config['dataset']} dataset.")
        print("x_bg shape:", x_bg.shape)
        print("x_bg:", x_bg[:5])
        x_bg_kmeans = shap.kmeans(x_bg, k=16).data
    else:
        x_bg_kmeans = shap.kmeans(x_bg, k=32).data
    e = shap.KernelExplainer(predict, x_bg_kmeans)
    shap_values = e.shap_values(x_shap).squeeze()
    return shap_values

if __name__ == "__main__":
    best_hparams = hparams
    for i in range(len(best_hparams)):
        config = best_hparams[i]
        config["fold"] = 1
        config["seed"] = 0
        save_dir = f"../ehr_datasets/{config['dataset']}/processed/fold_1/"
        os.makedirs(os.path.join(save_dir, 'dl_data'), exist_ok=True)

        for mode in ['val', 'test']:
        #for mode in ['test']:
            config["mode"] = mode
            print(config)
            x_bg, x_shap = get_background_and_shap_variables(config)
            shap_values = get_feature_importance(config, x_bg, x_shap)
            pd.to_pickle(shap_values, f"{save_dir}/dl_data/{config['model']}_{config['task']}_{mode}_shap.pkl")
            
            feature_names_url = f'{save_dir}/labtest_features.pkl'
            test_raw_x_url = f'{save_dir}/{mode}_raw_x.pkl'
            feature_names = pd.read_pickle(feature_names_url)
            test_raw_x = pd.read_pickle(test_raw_x_url)

            if config["dataset"] in ['mimic-iv']:
                features = shap_values[:, config["demo_dim"] + 3:]
                test_raw_x = np.array([x[-1] for x in test_raw_x])[:, config["demo_dim"] + 3:]
            else:
                features = shap_values[:, config["demo_dim"]:]
                test_raw_x = np.array([x[-1] for x in test_raw_x])[:, config["demo_dim"]:]
            print(features.shape, len(feature_names), test_raw_x.shape)

            all_features = []

            for feature_weight_item, raw_item in zip(features, test_raw_x):
                abs_sum = np.sum(np.abs(feature_weight_item))
                percents = (np.abs(feature_weight_item) / (abs_sum + 1e-12))*100  # Prevent Division by Zero
    
                last_feat_dict = {}
                for key, value, shap_val, perc in zip(feature_names, raw_item, feature_weight_item, percents):
                    last_feat_dict[key] = {
                        'value': value, 
                        'attention': abs(shap_val),        
                        'direction': 'higher' if shap_val >= 0 else 'lower',   
                        'percent': perc                     
                    }
                last_feat_dict_sort = dict(sorted(last_feat_dict.items(), key=lambda x: x[1]['attention'], reverse=True))
                selected_features = [item for item in last_feat_dict_sort.items()][:3]
                all_features.append(selected_features)
            pd.to_pickle(all_features, f"{save_dir}/dl_data/{config['model']}_{config['task']}_{mode}_features.pkl")

            
            outs = pd.read_pickle(f"./logs/test/{config['dataset']}/{config['task']}/{config['model']}/fold_1-seed_0/{mode}_outs.pkl")
            preds = outs['preds'].tolist()
            pd.to_pickle(preds, f"{save_dir}/dl_data/{config['model']}_{config['task']}_{mode}_output.pkl")
            embeddings = outs['embeddings']
            pd.to_pickle(embeddings, f"{save_dir}/dl_data/{config['model']}_{config['task']}_{mode}_embeddings.pkl")