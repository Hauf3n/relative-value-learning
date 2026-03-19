import argparse

def parse_arguments():
    args = argparse.ArgumentParser()

    # ALGORITHM
    args.add_argument('-gamma', type=float, default=0.99)
    args.add_argument('-gae_lambda', type=float, default=0.95)
    args.add_argument('-clip_coef', type=float, default=0.1)

    # WARMUP
    args.add_argument('-lr_warmup', type=bool, default=False)
    args.add_argument('-lr_warmup_frac', type=float, default=0.02)
    args.add_argument('-clip_warmup', type=bool, default=False)
    args.add_argument('-clip_warmup_frac', type=float, default=0.01)

    # ANNEALING
    args.add_argument('-anneal_lr', type=bool, default=True)
    args.add_argument('-lr_minimum', type=float, default=1e-5)
    args.add_argument('-anneal_clip', type=bool, default=True)
    args.add_argument('-clip_minimum', type=float, default=0.001)

    # OPTIMIZATION
    args.add_argument('-learning_rate', type=float, default=2.5e-4)
    args.add_argument('-learning_rate_vf', type=float, default=2.5e-4) # only used when encoder is not shared
    args.add_argument('-optimizer', default='adam')
    args.add_argument('-adam_eps', type=float, default=1e-5)
    args.add_argument('-clip_grad_norm', type=bool, default=True)
    args.add_argument('-max_grad_norm', type=float, default=0.5)
    args.add_argument('-epochs', type=int, default=5)
    args.add_argument('-num_minibatches', type=int, default=8)

    # VF NETWORK
    args.add_argument('-shared_encoder', type=bool, default=True)
    args.add_argument('-value_encoder', type=str, default='ppo_cnn', choices=['ppo_cnn', 'impala_cnn', 'impala_cnn_large']) 
    args.add_argument('-value_head', type=str, default='linear', choices=['linear', 'mlp_symmetric'])
    args.add_argument('-value_encoding_dimension', type=int, default=512)

    # VALUE LOSS
    args.add_argument('-value_loss_function', default='mse', choices=['huber', 'mse', 'l1', 'cauchy'])
    args.add_argument('-value_loss_coef', type=float, default=1.25)
    args.add_argument('-different_targets', type=int, default=5)
    args.add_argument('-clip_value_loss', type=bool, default=True)
    args.add_argument('-clip_value', type=float, default=0.15)

    # VALUE TARGET
    args.add_argument('-value_loss_target', type=str, default='n-step', choices=['1-step', 'n-step', 'lambda'])

    # RETURN: n-step 
    args.add_argument('-n_step_cutoff', type=int, default=6)
    args.add_argument('-anneal_n_step_cutoff', type=bool, default=True)
    args.add_argument('-n_step_cutoff_minimum', type=int, default=5)
    args.add_argument('-anneal_n_step_cutoff_frac', type=float, default=0.1)

    # RETURN: lambda 
    args.add_argument('-value_lambda', type=float, default=0.95)
    args.add_argument('-lambda_cutoff', type=int, default=20)
    args.add_argument('-anneal_value_lambda', type=bool, default=True)
    args.add_argument('-value_lambda_minimum', type=float, default=0.95)
    args.add_argument('-anneal_value_lambda_frac', type=float, default=0.1)

    # NORM
    args.add_argument('-value_gae_init', type=str, default='optimal', choices=['zeros', 'optimal'])

    # DATA SAMPLING
    args.add_argument('-boost_sampling_from_episode', type=float, default=0.33)

    # POLICY LOSS
    args.add_argument('-normalize_advantages', type=str, default='batch', choices=['minibatch', 'batch'])
    args.add_argument('-entropy_coef', type=float, default=0.00875)
    args.add_argument('-gae_fast', type=bool, default=True)
    
    # ENVIRONMENT
    args.add_argument('-environment', default='Breakout-v5')
    args.add_argument('-num_envs', type=int, default=8)
    args.add_argument('-num_steps', type=int, default=128)
    args.add_argument('-total_steps', type=int, default=10_000_000)
    args.add_argument('-early_stop_steps', type=int, default=10_000_000)
    

    # SCRIPT SETUP
    args.add_argument('-seed', type=int, default=2)
    args.add_argument('-use_random_seed', type=bool, default=False)
    args.add_argument('-device', default="cuda")
    args.add_argument('-torch_deterministic', type=bool, default=False)
    args.add_argument('-cudagraphs', type=bool, default=True)

    # WANDB
    args.add_argument('-wandb', type=bool, default=False)
    args.add_argument('-wandb_project_name', default='relative_value_learning') 
    args.add_argument('-wandb_entity', default='mahoe') # set your own entity here
    args.add_argument('-wandb_log_interval', type=int, default=1)
    args.add_argument('-wandb_hyperparameter_search', type=bool, default=False)
    
    return args.parse_args()