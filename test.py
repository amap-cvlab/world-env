import os
os.environ["NCCL_TIMEOUT"] = "108000"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["WANDB_KEY"] = "aec7ae7a2f334c49e42d8587829fc3f492c2fabc"
import sys
import time
import hydra
import wandb
import datetime
from hydra.utils import instantiate
from omegaconf import OmegaConf
from tqdm import tqdm

import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.dataloader import default_collate
import lib.utils.utils as utils
from lib.utils.logger import Logger
from lib.utils.dist_utils import sync_rollout_results_via_file

OmegaConf.register_new_resolver("eval", eval, replace=True)

def collate_fn_state(batch):
    # Process the special case first
    states = [item['init_state']['states'] for item in batch]
    max_len = max(s.shape[-1] for s in states)
    
    padded_states = []
    masks = []
    modified_batch = []
    
    for item in batch:
        # Pad states and create mask
        tensor = torch.as_tensor(item['init_state']['states']).float()
        pad_size = max_len - tensor.shape[-1]
        padded = torch.nn.functional.pad(tensor, (0, pad_size))
        padded_states.append(padded)
        
        mask = torch.ones(tensor.shape[-1], dtype=torch.bool)
        mask = torch.nn.functional.pad(mask, (0, pad_size), value=False)
        masks.append(mask)
        
        # Create a modified item without the special field
        modified_item = {key: item[key] for key in item.keys() if key != 'init_state'}
        modified_batch.append(modified_item)

    # Collate all other fields normally
    collated_batch = default_collate(modified_batch)
    
    # Add our processed states and mask back in
    collated_batch['init_state'] = {}
    collated_batch['init_state']['states'] = torch.stack(padded_states)
    collated_batch['init_state']['pad_mask'] = torch.stack(masks)
    
    return collated_batch

@hydra.main(config_path="config", version_base=None)
def main(cfg):
    seed = cfg.seed
    torch.manual_seed(seed)
    train_cfg = cfg.training

    # Initialize distributed training
    dist.init_process_group(backend='nccl', timeout=datetime.timedelta(seconds=108000))
    
    # Get distributed info
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device_id = rank % torch.cuda.device_count()
    device = f'cuda:{device_id}'
    torch.cuda.set_device(device)

    from libero.libero.benchmark import get_benchmark
    benchmark = get_benchmark(cfg.task.benchmark_name.lower())()
    # Split tasks across GPUs
    all_tasks = cfg.task.task_names_to_use
    if all_tasks is None:
        
        all_tasks = benchmark.get_task_names()
        print('using all tasks from benchmark', benchmark.name)
    rank_to_tasks = {rank_i: [] for rank_i in range(world_size)}
    for task_i, task_name in enumerate(all_tasks):
        rank_to_tasks[task_i % world_size].append(task_name)
    local_eval_tasks = rank_to_tasks[rank]

    if cfg.algo.rollout_training_task_names is not None:

        all_train_tasks = cfg.algo.rollout_training_task_names
        rank_to_tasks = {rank_i: [] for rank_i in range(world_size)}
        for task_i, task_name in enumerate(all_train_tasks):
            rank_to_tasks[task_i % world_size].append(task_name)
        local_train_tasks = rank_to_tasks[device_id]
    else:
        local_train_tasks = local_eval_tasks

    # Print from all ranks with synchronization
    print(f'[RANK {rank}] World size: {world_size}, Device: {device}, Tasks: {local_train_tasks}\n')

    # prepare iteration based training count
    total_examples = cfg.task.rollouts_per_env * len(all_tasks)
    steps_per_epoch = total_examples // cfg.train_dataloader.batch_size
    save_interval_steps = train_cfg.save_interval
    
    if train_cfg.n_steps != -1:
        total_steps = train_cfg.n_steps
    else:
        total_steps = steps_per_epoch * train_cfg.n_epochs
    
    if train_cfg.rollout_steps != -1:
        rollout_interval_steps = train_cfg.rollout_steps
    else:
        rollout_interval_steps = steps_per_epoch * cfg.rollout.interval
    
    if rank == 0:
        print('Training Configuration:')
        print(f"\tTotal Examples per Epoch: {total_examples}")
        print(f"\tSteps per Epoch: {steps_per_epoch}")
        print(f"\tTotal Steps: {total_steps}")
        print(f"\tSave Interval Steps: {save_interval_steps}")
        print(f"\tRollout Interval Steps: {rollout_interval_steps}")

    # Load model using OpenVLA approach
    # Pass device_id to the policy - OpenVLAPolicy will handle DDP wrapping internally
    model = instantiate(cfg.algo.policy, device_id=device_id, init_wm=False)
    
    experiment_dir, experiment_name = utils.get_experiment_dir(cfg)

    if rank == 0:
        print('Saving to:', experiment_dir)
        print('Experiment name:', experiment_name)
        os.makedirs(experiment_dir, exist_ok=True)
        wandb.init(
            dir=experiment_dir,
            name=experiment_name,
            config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging
        )

        logger = Logger(train_cfg.log_interval)
    else:
        logger = None


    if cfg.rollout.enabled:
        num_parallel_envs = cfg.algo.env_runner.num_parallel_envs
        print(f'Eval env num_parallel_envs: {num_parallel_envs}')
        eval_env_runner = instantiate(cfg.algo.env_runner, task_names_to_use=local_eval_tasks, num_parallel_envs=num_parallel_envs, max_episode_length=None, use_laplace_sampling=False, scale_factor=1.0)
        if cfg.algo.eval_only:
            model.model.eval()
            rollout_results = eval_env_runner.run(model, n_video=0, do_tqdm=train_cfg.use_tqdm)
            print(f'[RANK {rank}] Rollout results: {rollout_results}')
            sync_rollout_results_via_file(rollout_results, logger, 0, experiment_dir)
            dist.destroy_process_group()
            return

    if rank == 0:
        wandb.finish()

if __name__ == "__main__":
    main() 