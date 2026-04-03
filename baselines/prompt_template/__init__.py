import importlib

def load_prompt_template(dataset_name: str):
    module_name = f"baselines.prompt_template.template_{dataset_name}"
    return importlib.import_module(module_name)
