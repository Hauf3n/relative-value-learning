# Relative Value Learning (ICLR 2026)

Implementation of [Relative Value Learning](https://openreview.net/pdf?id=ulTRUwrzt9) in PyTorch.

## Requirements

Use the code with `Python 3.11.13` and install all requirements:
```
pip install -r requirements.txt
```

## Experiments

Execute the following command to run an experiment:  
```
python run.py -environment Breakout-v5 -wandb False
```
and with W&B logging use:
```
python run.py -environment Breakout-v5 -wandb True -wandb_entity your_name
```

