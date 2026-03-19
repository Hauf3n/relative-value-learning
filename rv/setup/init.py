import wandb
import time
import json
import torch
from pathlib import Path
from setup.args import parse_arguments
from setup.wandb_setup import get_wandb_sweep_config

def create_directory(path):
    try:
        Path(path).mkdir(parents=True, exist_ok=True)
    except OSError as error:
        print(f"Error creating directory {path}: {error}")

def calculate_script_end_time(hours, minutes):
    script_start_time = time.time()
    script_end_time = script_start_time + (hours * 3600 + minutes * 60)
    start_time_formatted = time.strftime('%H:%M:%S %d-%m-%Y', time.localtime(script_start_time))
    end_time_formatted = time.strftime('%H:%M:%S %d-%m-%Y', time.localtime(script_end_time))
    print(f"Start: {start_time_formatted} | End: {end_time_formatted}")
    return script_end_time

def update_args_with_wandb_config(arguments):
    config = wandb.config
    for key in vars(arguments).keys():
        if key not in config.keys():
            config[key] = getattr(arguments, key)
    vars(config)["device"] = torch.device(arguments.device)
    #vars(config)["dtype"] = arguments.dtype

    return config

def read_dict_from_file(filename):
    with open(filename, 'r') as file:
        data = json.load(file)
    return data

def write_dict_to_file(data_dict, filename):
    with open(filename, 'w') as file:
        json.dump(data_dict, file)

def init():

    torch.compiler.reset()
    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    # check if necessary (cluster dependent)
    torch.set_num_threads(1) 
    torch.set_num_interop_threads(1)

    # init
    args = parse_arguments()
    wandb_config = get_wandb_sweep_config()

    # additional arguments
    args.device = torch.device(args.device)
    args.project_path = f"_{args.wandb_project_name}"   
    
    return args, wandb_config

if __name__ == '__main__':
    print(init())
