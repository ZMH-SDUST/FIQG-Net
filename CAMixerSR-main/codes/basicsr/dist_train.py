import argparse
import datetime
import logging
import math
import os
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from os import path as osp

from basicsr.data import build_dataloader, build_dataset
from basicsr.data.data_sampler import EnlargedSampler
from basicsr.data.prefetch_dataloader import CPUPrefetcher, CUDAPrefetcher
from basicsr.models import build_model
from basicsr.utils import (
    AvgTimer, MessageLogger, check_resume, get_env_info, get_root_logger, get_time_str,
    init_tb_logger, init_wandb_logger, make_exp_dirs, mkdir_and_rename, scandir
)
from basicsr.utils.options import copy_opt_file, dict2str, parse_options


def setup_ddp(rank, world_size):
    dist.init_process_group(backend='nccl', init_method='env://', world_size=world_size, rank=rank)
    torch.cuda.set_device(rank)


def cleanup_ddp():
    dist.destroy_process_group()


def init_tb_loggers(opt):
    if (opt['logger'].get('wandb') is not None) and (opt['logger']['wandb'].get('project') is not None) and ('debug' not in opt['name']):
        assert opt['logger'].get('use_tb_logger') is True
        init_wandb_logger(opt)
    tb_logger = None
    if opt['logger'].get('use_tb_logger') and 'debug' not in opt['name'] and opt['rank'] == 0:
        tb_logger = init_tb_logger(log_dir=osp.join(opt['root_path'], 'tb_logger', opt['name']))
    return tb_logger


def create_train_val_dataloader(opt, logger):
    train_loader, val_loaders = None, []
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train':
            dataset_enlarge_ratio = dataset_opt.get('dataset_enlarge_ratio', 1)
            train_set = build_dataset(dataset_opt)
            train_sampler = EnlargedSampler(train_set, opt['world_size'], opt['rank'], dataset_enlarge_ratio)
            train_loader = build_dataloader(
                train_set, dataset_opt, num_gpu=opt['num_gpu'], dist=True,
                sampler=train_sampler, seed=opt['manual_seed'])
            num_iter_per_epoch = math.ceil(len(train_set) * dataset_enlarge_ratio / (
                dataset_opt['batch_size_per_gpu'] * opt['world_size']))
            total_iters = int(opt['train']['total_iter'])
            total_epochs = math.ceil(total_iters / num_iter_per_epoch)
            if opt['rank'] == 0:
                logger.info('Training statistics:'
                            f'\n\tNumber of train images: {len(train_set)}'
                            f'\n\tDataset enlarge ratio: {dataset_enlarge_ratio}'
                            f'\n\tBatch size per GPU: {dataset_opt["batch_size_per_gpu"]}'
                            f'\n\tWorld size (gpu number): {opt["world_size"]}'
                            f'\n\tIters per epoch: {num_iter_per_epoch}'
                            f'\n\tTotal epochs: {total_epochs}; total iters: {total_iters}')
        elif phase.split('_')[0] == 'val':
            val_set = build_dataset(dataset_opt)
            val_loader = build_dataloader(val_set, dataset_opt, num_gpu=opt['num_gpu'], dist=True)
            if opt['rank'] == 0:
                logger.info(f'Validation set [{dataset_opt["name"]}] size: {len(val_set)}')
            val_loaders.append(val_loader)
        else:
            raise ValueError(f"Unknown phase {phase}")

    return train_loader, train_sampler, val_loaders, total_epochs, total_iters


def load_resume_state(opt):
    resume_state_path = None
    if opt['auto_resume']:
        state_path = osp.join('experiments', opt['name'], 'training_states')
        if osp.isdir(state_path):
            states = list(scandir(state_path, suffix='state', recursive=False, full_path=False))
            if states:
                states = [float(v.split('.state')[0]) for v in states]
                resume_state_path = osp.join(state_path, f'{max(states):.0f}.state')
                opt['path']['resume_state'] = resume_state_path
    elif opt['path'].get('resume_state'):
        resume_state_path = opt['path']['resume_state']

    if resume_state_path is None:
        return None

    device_id = torch.cuda.current_device()
    resume_state = torch.load(resume_state_path, map_location=lambda storage, loc: storage.cuda(device_id))
    check_resume(opt, resume_state['iter'])
    return resume_state


def train_pipeline(rank, world_size, root_path, args):
    setup_ddp(rank, world_size)

    opt, _ = parse_options(root_path, is_train=True)
    opt['rank'] = rank
    opt['world_size'] = world_size
    opt['num_gpu'] = world_size
    opt['root_path'] = root_path
    torch.backends.cudnn.benchmark = True

    resume_state = load_resume_state(opt)
    if rank == 0 and resume_state is None:
        make_exp_dirs(opt)
        if opt['logger'].get('use_tb_logger') and 'debug' not in opt['name']:
            mkdir_and_rename(osp.join(opt['root_path'], 'tb_logger', opt['name']))

    if rank == 0:
        copy_opt_file(args.opt, opt['path']['experiments_root'])

    log_file = osp.join(opt['path']['log'], f"train_{opt['name']}_{get_time_str()}.log")
    logger = get_root_logger(logger_name='basicsr', log_level=logging.INFO, log_file=log_file if rank == 0 else None)
    if rank == 0:
        logger.info(get_env_info())
        logger.info(dict2str(opt))

    tb_logger = init_tb_loggers(opt) if rank == 0 else None
    train_loader, train_sampler, val_loaders, total_epochs, total_iters = create_train_val_dataloader(opt, logger)
    model = build_model(opt)

    # DDP model wrap
    model.network_g = torch.nn.parallel.DistributedDataParallel(
        model.network_g.to(rank), device_ids=[rank], find_unused_parameters=True)
    if resume_state:
        model.resume_training(resume_state)
        logger.info(f"Resumed at epoch {resume_state['epoch']}, iter {resume_state['iter']}")
        start_epoch = resume_state['epoch']
        current_iter = resume_state['iter']
    else:
        start_epoch, current_iter = 0, 0

    msg_logger = MessageLogger(opt, current_iter, tb_logger) if rank == 0 else None

    prefetch_mode = opt['datasets']['train'].get('prefetch_mode')
    if prefetch_mode == 'cuda':
        prefetcher = CUDAPrefetcher(train_loader, opt)
    else:
        prefetcher = CPUPrefetcher(train_loader)

    logger.info(f"Training starts at epoch {start_epoch}, iter {current_iter}")
    data_timer, iter_timer = AvgTimer(), AvgTimer()
    start_time = time.time()

    for epoch in range(start_epoch, total_epochs + 1):
        train_sampler.set_epoch(epoch)
        prefetcher.reset()
        train_data = prefetcher.next()
        while train_data is not None:
            data_timer.record()
            current_iter += 1
            if current_iter > total_iters:
                break
            model.update_learning_rate(current_iter, warmup_iter=opt['train'].get('warmup_iter', -1))
            model.feed_data(train_data)
            model.optimize_parameters(current_iter)
            iter_timer.record()

            if rank == 0:
                if current_iter == 1:
                    msg_logger.reset_start_time()
                if current_iter % opt['logger']['print_freq'] == 0:
                    log_vars = {
                        'epoch': epoch,
                        'iter': current_iter,
                        'lrs': model.get_current_learning_rate(),
                        'time': iter_timer.get_avg_time(),
                        'data_time': data_timer.get_avg_time()
                    }
                    log_vars.update(model.get_current_log())
                    msg_logger(log_vars)

                if current_iter % opt['logger']['save_checkpoint_freq'] == 0:
                    logger.info('Saving checkpoint.')
                    model.save(epoch, current_iter)

                if opt.get('val') is not None and current_iter % opt['val']['val_freq'] == 0:
                    for val_loader in val_loaders:
                        model.validation(val_loader, current_iter, tb_logger, opt['val']['save_img'])

            data_timer.start()
            iter_timer.start()
            train_data = prefetcher.next()

    if rank == 0:
        consumed_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
        logger.info(f'Training finished. Time: {consumed_time}')
        logger.info('Saving final model.')
        model.save(epoch=-1, current_iter=-1)
        if opt.get('val') is not None:
            for val_loader in val_loaders:
                model.validation(val_loader, current_iter, tb_logger, opt['val']['save_img'])
        if tb_logger:
            tb_logger.close()

    cleanup_ddp()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=str, required=True, help='Path to options YAML file.')
    parser.add_argument('--launcher', choices=['none', 'pytorch'], default='none', help='Distributed training launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args()

    root_path = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir))
    world_size = torch.cuda.device_count()

    train_pipeline(args.local_rank, world_size, root_path, args)
