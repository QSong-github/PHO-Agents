def check_metric_is_better(cur_best, main_metric, score, task):
    if task in ["outcome"]:
        if cur_best == {}:
            return True
        if score > cur_best[main_metric]:
            return True
        return False
    else:
        raise ValueError(f"Task not supported: {task}!")