import os
#os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import sys
import traceback
import copy
import random
from collections import deque
import envpool
import numpy as np
import tensordict
import torch
import torch.optim as optim
import tqdm
import wandb
from tensordict import from_module
from tensordict.nn import CudaGraphModule
from loss.update import *
from loss.gae import *
from loss.relative_value_loss import *
from loss.target_1 import *
from loss.target_n import *
from loss.target_lambda import *
from loss.target_sampling import *
from environment.rollout import *
from setup.init import *
from setup.wandb_setup import *
from environment.stats import *
from models.agent import Agent

# stupid dynamo
import torch._dynamo
torch._dynamo.config.capture_dynamic_output_shape_ops = True 
torch._dynamo.config.capture_scalar_outputs = True
os.environ["TORCHDYNAMO_INLINE_INBUILT_NN_MODULES"] = "1"

torch.compiler.reset()
torch.cuda.empty_cache()
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

def run():

    # INITIALIZE W&B 
    global args, wandb_x
    wandb_x.reset()
    initialize_wandb(args)
    if args.wandb_hyperparameter_search:
        args = update_args_with_wandb_config(args)
    
    if args.use_random_seed:
        vars(args)["seed"] = random.randint(0, 2**24)

    # SEEDING
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    # BATCH SIZE
    device = args.device
    batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = batch_size // args.num_minibatches
    args.batch_size = args.num_minibatches * args.minibatch_size
    args.num_iterations = args.total_steps // args.batch_size

    # PRINTS FOR SANITY
    print(f"####################")
    print(f"Seed: {args.seed}")
    print(f"Environment: {args.environment}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Clip: {args.clip_coef}")
    print(f"Batch size: {args.batch_size}")
    print(f"Minibatch size: {args.minibatch_size}")
    print(f"Device: {args.device}")
    print(f"####################")


    # ENVIRONMENT
    if "SpaceInvaders" in args.environment:
        envs = envpool.make(
            args.environment,
            env_type="gym",
            num_envs=args.num_envs,
            episodic_life=True,
            reward_clip=True,
            seed=args.seed,
            frame_skip=3,
            num_threads=args.num_envs,

        )
    else:
        envs = envpool.make(
            args.environment,
            env_type="gym",
            num_envs=args.num_envs,
            episodic_life=True,
            reward_clip=True,
            seed=args.seed,
            num_threads=args.num_envs,
        )
    envs.num_envs = args.num_envs
    envs.single_action_space = envs.action_space
    envs.single_observation_space = envs.observation_space
    envs = RecordEpisodeStatistics(envs)

    # AGENT
    agent = Agent(envs, args)
    agent_inference = Agent(envs, args)
    agent_inference_p = from_module(agent).data
    agent_inference_p.to_module(agent_inference)


    if args.shared_encoder:
         # OPTIMIZER
        optimizer = optim.Adam(
            agent.parameters(),
            lr=torch.tensor(args.learning_rate, device=device),
            eps=1e-5,
            capturable=args.cudagraphs,
            fused=True,
        )
        # DUMMY OPTIMIZER
        my_dummy_parameters = [torch.nn.Parameter(torch.empty(0, device=device))]
        optimizer_vf = optim.Adam(
            my_dummy_parameters,
            lr=torch.tensor(args.learning_rate_vf, device=device),
            eps=1e-5,
            capturable=args.cudagraphs,
            fused=True,
        )
    else:    
        # OPTIMIZER POLICY
        optimizer = optim.Adam(
            agent.policy.parameters(),
            lr=torch.tensor(args.learning_rate, device=device),
            eps=1e-5,
            capturable=args.cudagraphs,
            fused=True,
        )
        # OPTIMIZER VALUE FUNCTION
        optimizer_vf = optim.Adam(
            list(agent.rv_encoder.parameters()) + list(agent.rv_head.parameters()),
            lr=torch.tensor(args.learning_rate_vf, device=device),
            eps=1e-5,
            capturable=args.cudagraphs,
            fused=True,
        )

    # UPDATER
    update_trainer = Updater(agent, optimizer, optimizer_vf, args)
    update = tensordict.nn.TensorDictModule(
        update_trainer.update,
        in_keys=["obs", "actions", "logprobs", "advantages", "rewards", "next_done", "next_obs", "current_done", "rv_target", "obs_target", "old_deltas"],
        out_keys=["pg_loss", "rv_loss", "entropy_loss", "newlogprob", "gn", "approx_kl", "clipfrac", "clipfrac_value"],
    )

    # CUDAGRAPHS
    policy = agent_inference.get_action
    if args.cudagraphs:
        policy = CudaGraphModule(policy, warmup=25)
        update = CudaGraphModule(update, warmup=25)
        gae = torch.compile(gae_fast, fullgraph=False)

    # TRAIN LOOP
    current_obs = torch.tensor(envs.reset()[0], device=device, dtype=torch.uint8)
    current_done = torch.zeros(args.num_envs, device=device, dtype=torch.uint8)
    avg_returns = deque(maxlen=100)
    global_step = 0
    pbar = tqdm.tqdm(range(1, args.num_iterations + 1))
    for iteration in pbar:

        # ANNEALINGS
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lr_now = max(args.lr_minimum, frac * args.learning_rate)
            optimizer.param_groups[0]["lr"].copy_(lr_now)
            optimizer_vf.param_groups[0]["lr"].copy_(lr_now)

        if args.lr_warmup:
            frac = (iteration - 1.0) / (args.num_iterations * args.lr_warmup_frac)
            if frac < 1:
                lr_now = min(args.learning_rate, frac * args.learning_rate)
                lr_now = max(lr_now, 1e-4)
                optimizer.param_groups[0]["lr"].copy_(lr_now)
                optimizer_vf.param_groups[0]["lr"].copy_(lr_now)

        if args.anneal_clip:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            clip_now = max(args.clip_minimum, frac * args.clip_coef)
            update_trainer.clip_coef = clip_now

        if args.clip_warmup:
            frac = (iteration - 1.0) / (args.num_iterations * args.clip_warmup_frac)
            if frac < 1:
                clip_now = min(args.clip_coef, frac * args.clip_coef)
                clip_now = max(clip_now, 0.05)
                update_trainer.clip_coef = clip_now

        if args.anneal_n_step_cutoff:
            frac = 1.0 - (iteration - 1.0) / (args.num_iterations*args.anneal_n_step_cutoff_frac)
            frac = max(0.0, frac)
            diff = args.n_step_cutoff - args.n_step_cutoff_minimum
            n_step_cutoff_now = int(args.n_step_cutoff_minimum + frac * diff)

        if args.anneal_value_lambda:
            frac = 1.0 - (iteration - 1.0) / (args.num_iterations*args.anneal_value_lambda_frac)
            frac = max(0.0, frac)
            diff = args.value_lambda - args.value_lambda_minimum
            value_lambda_now = args.value_lambda_minimum + frac * diff

        # ROLLOUT
        data, current_obs, current_done = rollout(envs, policy, current_obs, current_done, args.num_steps, device, avg_returns)

        # GAE
        if args.environment in ["Pong-v5"]: # for testing
            gae(agent, data, args.gae_lambda, args.gamma, "zeros", args)
        else:
            gae(agent, data, args.gae_lambda, args.gamma, args.value_gae_init, args)

        # VALUE TARGET (1-step / n-step / lambda)

        rv_targets  = []  # targets for each epoch (relative value)
        obs_targets = []  # targets for each epoch (observation)
        old_deltas  = []  # targets for each epoch (clipping for relative value)

        epochs_b_inds        = []
        epochs_b_inds_target = []

        if args.value_loss_target == "n-step" or args.value_loss_target == "lambda":
            prepare_data(data, args) # add discounted reward sums and max_n_step

        # delete the invalid steps in each episode (envpool specific)
        episodes = split_into_episodes(data, args, remove_last_step_from_terminal=True)

        # save episode lengths/offsets
        episode_lengths = [len(ep["obs"]) for ep in episodes]
        episode_offsets = torch.tensor([0] + list(torch.cumsum(torch.tensor(episode_lengths), dim=0).tolist()), device=device)

        # put them back together
        data = tensordict.cat(episodes, 0)
        data = data.view(-1)

        if args.value_loss_target == "n-step" or args.value_loss_target == "lambda":
            data = data[data["max_n_step"] > 0] # remove invalid timesteps (max_n_step=0)

        # encode obs (fast targets computation)
        with torch.no_grad():
            data["encoded_obs"] = agent.encode(data["obs"])
            data["encoded_next_obs"] = agent.encode(data["next_obs"])

        # for each epoch compute the (random) minibatch indices
        for _ in range(args.epochs):

            b_inds = torch.randperm(data.shape[0], device=device)
            b_inds_target = get_target_indices(b_inds, episode_offsets, p_same=args.boost_sampling_from_episode, exclude_self=True, exact_p=False)
            
            # compute targets
            if args.value_loss_target == "1-step":
                targets, target_obs, old_delta = rv_1_step_target(data[b_inds], data[b_inds_target], agent, args.gamma)

            elif args.value_loss_target == "n-step":

                if args.anneal_n_step_cutoff:
                    targets, target_obs, old_delta = rv_n_step_target(data, b_inds, b_inds_target, agent, args.gamma, n_step_cutoff_now, args)
                else:
                    targets, target_obs, old_delta = rv_n_step_target(data, b_inds, b_inds_target, agent, args.gamma, args.n_step_cutoff, args)

            elif args.value_loss_target == "lambda":

                if args.anneal_value_lambda:
                    targets, target_obs, old_delta = rv_lambda_target(data, b_inds, b_inds_target, agent, args.gamma, args.lambda_cutoff, value_lambda_now)
                else:
                    targets, target_obs, old_delta = rv_lambda_target(data, b_inds, b_inds_target, agent, args.gamma, args.lambda_cutoff, args.value_lambda)

            # ordering
            correct_order_targets = torch.empty_like(targets)
            correct_order_target_obs = torch.empty_like(target_obs)
            correct_order_old_deltas = torch.empty_like(old_delta)

            correct_order_targets[b_inds] = targets
            correct_order_target_obs[b_inds] = target_obs
            correct_order_old_deltas[b_inds] = old_delta

            if args.value_loss_target == "lambda":
                rv_targets.append(targets)  # already in correct order
            else:
                rv_targets.append(correct_order_targets)

            obs_targets.append(correct_order_target_obs)
            old_deltas.append(correct_order_old_deltas)

            # split into minibatches
            epochs_b_inds.append(b_inds.split(args.minibatch_size))
            epochs_b_inds_target.append(b_inds_target.split(args.minibatch_size))

        # normalize advantages on the whole batch
        if args.normalize_advantages == "batch":
            data["advantages"] = (data["advantages"] - data["advantages"].mean()) / (data["advantages"].std() + 1e-8)

        ### UPDATE ###
        update_trainer.optimize_policy = True
        for epoch in range(args.epochs):
            
            # load target data
            rv_target = rv_targets[epoch%args.different_targets]
            obs_target = obs_targets[epoch%args.different_targets]
            old_delta = old_deltas[epoch%args.different_targets]

            approx_kls = []
            for i, (b, _) in enumerate(zip(epochs_b_inds[epoch], epochs_b_inds_target[epoch])):

                # drop last minibatch
                if len(b) < args.minibatch_size:
                    continue

                # skip batches
                if i >= 8:
                    break
                
                # load minibatch and add target data
                container_local = data[b]
                container_local["obs_target"] = obs_target[b]
                container_local["rv_target"] = rv_target[b]
                container_local["old_deltas"] = old_delta[b]

                out = update(container_local, tensordict_out=tensordict.TensorDict())

                approx_kls.append(out["approx_kl"].detach().cpu().item())

            if torch.mean(torch.tensor(approx_kls)) > 0.0225:
                update_trainer.optimize_policy = False

        # LOGGING
        pbar.set_description(f"Avg return: {np.array(avg_returns).mean():.2f}")
        ### WANDB LOGGING ###
        if args.wandb and iteration % args.wandb_log_interval == 0:
            
            with torch.no_grad():
                
                logs = {    
                        "episode_return": np.array(avg_returns).mean(),
                        "pg_loss": out["pg_loss"],
                        "rv_loss": out["rv_loss"],
                        "gn": out["gn"].mean(),
                        "logprobs": data["logprobs"].mean(),
                        "advantages": data["advantages"].mean(),
                        "approx_kl": out["approx_kl"],
                        "clipfrac": out["clipfrac"],
                        "clipfrac_value": out["clipfrac_value"],
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "clip_coef": update_trainer.clip_coef

                    }
   
            wandb.log(
                logs, step=global_step
            )
        
        # ENVIRONMENT
        global_step += data.numel()

        # stop early
        if global_step >= args.early_stop_steps:
            break

    envs.close()
    
if __name__ == '__main__':
    global args

    try:
        arguments, wandb_sweep_config = init()
        args = copy.deepcopy(arguments)

        if arguments.wandb_hyperparameter_search:
            sweep_path = os.path.join(os.getcwd(), "sweep.data") 

            if os.path.isfile(sweep_path):
                sweep_id = read_dict_from_file(sweep_path)["sweep_id"]
            else:
                sweep_id = wandb.sweep(wandb_sweep_config, project=arguments.wandb_project_name)
                write_dict_to_file({"sweep_id":sweep_id}, sweep_path)

            wandb.agent(sweep_id, run, project=arguments.wandb_project_name, count=1)
            args = copy.deepcopy(arguments)

        else:
            run()
    
    except Exception as e:
        print(traceback.print_exc(), file=sys.stderr)
        exit(1)

    finally:
        wandb.finish()

