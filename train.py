import argparse
import datetime
import random
import time
from pathlib import Path
import torch.nn as nn
import torch
from torch.utils.data import DataLoader, DistributedSampler

from crowd_datasets import build_dataset
from engine import *
from models import build_model
import os
from tensorboardX import SummaryWriter
import warnings
warnings.filterwarnings('ignore')

def get_args_parser():
    parser = argparse.ArgumentParser('Set parameters', add_help=False)
    parser.add_argument('--lr', default=1e-3, type=float)
    parser.add_argument('--lr_backbone', default=1e-5, type=float)
    parser.add_argument('--lr_drop', default=50, type=int)

    parser.add_argument('--batch_size', default=2, type=int)
    parser.add_argument('--epochs', default=400, type=int)
    # dataset parameters
    parser.add_argument('--dataset_file', default='ALGAL')
    parser.add_argument('--data_root', default='/home/rqjia/cell_count/dataset/algae',
                        help='path where the dataset is')
    
    parser.add_argument('--output_dir', default='./log',
                        help='path where to save, empty for no saving')
    parser.add_argument('--checkpoints_dir', default='./ckpt',
                        help='path where to save checkpoints, empty for no saving')
    parser.add_argument('--tensorboard_dir', default='./runs',
                        help='path where to save, empty for no saving')

    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--eval_freq', default=5, type=int,
                        help='frequency of evaluation, default setting is evaluating in every 5 epoch')
    parser.add_argument('--gpu_id', default=1, type=int, help='the gpu used for training')

    return parser

def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = '{}'.format(args.gpu_id)

    file_id = str(time.time())
    dir_log = os.path.join(args.output_dir, file_id, args.output_dir)
    if os.path.exists(dir_log) is False:
        os.makedirs(dir_log)
    dir_checkpoints_dir = os.path.join(args.output_dir, file_id, args.checkpoints_dir)
    if os.path.exists(dir_checkpoints_dir) is False:
        os.makedirs(dir_checkpoints_dir)
    dir_runs = os.path.join(args.output_dir, file_id, args.tensorboard_dir)
    if os.path.exists(dir_runs) is False:
        os.makedirs(dir_runs)
    # create the logging file
    run_log_name = os.path.join(dir_log, 'run_log.txt')
    run_log_mae_mse = os.path.join(dir_log, 'run_log_mae_mse.txt')

    with open(run_log_name, "w") as log_file:
        log_file.write('Eval Log %s\n' % time.strftime("%c"))

    if args.frozen_weights is not None:
        assert args.masks, "Frozen training is meant for segmentation only"
    # backup the arguments
    print(args)
    with open(run_log_name, "a") as log_file:
        log_file.write("{}".format(args))

    
    # fix the seed for reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    # create the dataset
    loading_data = build_dataset(args=args)
    # create the training and valiation set
    train_set, val_set = loading_data(args.data_root)
    # create the sampler used during training
    sampler_train = torch.utils.data.RandomSampler(train_set)
    sampler_val = torch.utils.data.SequentialSampler(val_set)
    batch_sampler_train = torch.utils.data.BatchSampler(
        sampler_train, args.batch_size, drop_last=True)
    
    data_loader_train = DataLoader(train_set, batch_sampler=batch_sampler_train,collate_fn=utils.collate_fn_crowd, num_workers=args.num_workers)

    data_loader_val = DataLoader(val_set, 1, sampler=sampler_val,collate_fn=utils.collate_fn_crowd, drop_last=False, num_workers=args.num_workers)

    model, criterion = build_model(args, num_cls=train_set.get_number_of_class(), training=True)
   
    model.to(device)
    criterion.to(device)

    model_without_ddp = model

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
   
    param_dicts = [
        {"params": [p for n, p in model_without_ddp.named_parameters() if "backbone" not in n and p.requires_grad]},
        {
            "params": [p for n, p in model_without_ddp.named_parameters() if "backbone" in n and p.requires_grad],
            "lr": args.lr_backbone,
        },
    ]
    optimizer = torch.optim.Adam(param_dicts, lr=args.lr)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)

    if args.frozen_weights is not None:
        checkpoint = torch.load(args.frozen_weights, map_location='cpu')
        model_without_ddp.detr.load_state_dict(checkpoint['model'])
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        model_without_ddp.load_state_dict(checkpoint['model'])
        if not args.eval and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            args.start_epoch = checkpoint['epoch'] + 1


    start_time = time.time()
    mae = []
    mse = []
    count_precision= []
    acc = []

    mae2 = []
    mse2 = []
    count_precision2 = []
    writer = SummaryWriter(dir_runs)
    step = 0
    for epoch in range(args.start_epoch, args.epochs):
        t1 = time.time()
        stat = train_one_epoch(
            model, criterion, data_loader_train, optimizer, device, epoch,
            args.clip_max_norm)

        if writer is not None:
            with open(run_log_name, "a") as log_file:
                log_file.write("loss/loss@{}: {}".format(epoch, stat['loss']))
                log_file.write("loss/loss_loc_cls@{}: {}".format(epoch, stat['loss_loc_cls']))
                log_file.write("loss/loss_cell_map@{}: {}".format(epoch, stat['loss_cell_map']))
                log_file.write("loss/loss_algae_cls@{}: {}".format(epoch, stat['loss_algae_cls']))
                log_file.write("loss/loss_cell_number@{}: {}".format(epoch, stat['loss_cell_number']))


            writer.add_scalar('loss/loss', stat['loss'], epoch)
            writer.add_scalar('loss/loss_loc_cls', stat['loss_loc_cls'], epoch)
            writer.add_scalar('loss/loss_cell_map', stat['loss_cell_map'], epoch)
            writer.add_scalar('loss/loss_algae_cls', stat['loss_algae_cls'], epoch)
            writer.add_scalar('loss/loss_cell_number', stat['loss_cell_number'], epoch)

        t2 = time.time()
        print('[ep %d][lr %.7f][%.2fs]' % \
              (epoch, optimizer.param_groups[0]['lr'], t2 - t1))
        with open(run_log_name, "a") as log_file:
            log_file.write('[ep %d][lr %.7f][%.2fs]' % (epoch, optimizer.param_groups[0]['lr'], t2 - t1))
        lr_scheduler.step()
        checkpoint_latest_path = os.path.join(dir_checkpoints_dir, 'latest.pth')
        torch.save({
            'model': model_without_ddp.state_dict(),
        }, checkpoint_latest_path)
        if ((epoch+1) % args.eval_freq == 0) and (epoch != 0):
            t1 = time.time()
            result = evaluate_crowd_no_overlap(model, data_loader_val, device,num_cls=train_set.get_number_of_class())
            t2 = time.time()

            mae.append(result[0])
            mse.append(result[1])
            acc.append(result[2])

            maes_cls = result[3]
            mses_cls = result[4]

            conf_matrix = result[5]  
            mae2.append(result[6])
            mse2.append(result[7])
            maes_cls2 = result[8]
            mses_cls2 = result[9]
            count_precision.append(result[10])
            count_precision_cls = result[11]
            count_precision2.append(result[12])
            count_precision_cls2 = result[13]

            cell_number_dist1_pre = result[14]
            cell_pre_algaes1 = []
            for _key in cell_number_dist1_pre.keys():
                cell_pre_algaes1.append(cell_number_dist1_pre[_key])
            cell_algae_mean1 = np.mean(np.array(cell_pre_algaes1))

            cell_number_dist2_pre = result[15]
            cell_pre_algaes2 = []
            for _key in cell_number_dist2_pre.keys():
                cell_pre_algaes2.append(cell_number_dist2_pre[_key])
            cell_algae_mean2 = np.mean(np.array(cell_pre_algaes2))

            with open(os.path.join(dir_log, 'confusion_matrix.csv'), "w", newline='') as f:
                writer_csv = csv.writer(f)
                for row in conf_matrix.tolist():
                    writer_csv.writerow(row)
            print("mae1:", result[0], "mse1:", result[1], "acc1:", result[2], " count_err1:", result[10]," cnt_pre1:",cell_algae_mean1, "time:", t2 - t1 )
            print("mae2:", result[6], "mse2:", result[7], "acc2:", result[2], " count_err2:", result[12]," cnt_pre2:",cell_algae_mean2, "time:", t2 - t1 )
            with open(run_log_name, "a") as log_file:
                log_file.write("mae1:{}, mse1:{}, acc1:{}, time1:{}, count_err1:{}, cnt_pre1:{}".format(result[0],
                                result[1], result[2], t2 - t1, result[10], cell_algae_mean1))
                log_file.write("mae2:{}, mse2:{}, acc2:{}, time2:{}, count_err2:{}, cnt_pre2:{}".format(result[6],
                                                                                           result[7], result[2], t2 - t1, result[12], cell_algae_mean2))

            with open(run_log_mae_mse, "a") as log_file:
                log_file.write("====================epoch:{}====================\n".format(epoch))
                mae_cls = ''
                mse_cls = ''
                pre_cls = ''
                pre_cnt = ''
                for _key in maes_cls.keys():
                    mae_cls += '  ' + _key + '_' + str(round(maes_cls[_key], 4))
                    mse_cls += '  ' + _key + '_' + str(round(mses_cls[_key], 4))
                    pre_cls += '  ' + _key + '_' + str(round(count_precision_cls[_key], 4))
                    pre_cnt += '  ' + _key + '_' + str(round(cell_number_dist1_pre[_key], 4))
                log_file.write("mae_cls1:{}\nmse_cls1:{}\ncount_err_cls1:{}\ncnt_pre1:{}  \n".format(mae_cls, mse_cls, pre_cls,pre_cnt))

                mae_cls2 = ''
                mse_cls2 = ''
                pre_cls2 = ''
                pre_cnt2 = ''
                for _key in maes_cls2.keys():
                    mae_cls2 += '  ' + _key + '_' + str(round(maes_cls2[_key], 4))
                    mse_cls2 += '  ' + _key + '_' + str(round(mses_cls2[_key], 4))
                    pre_cls2 += '  ' + _key + '_' + str(round(count_precision_cls2[_key], 4))
                    pre_cnt2 += '  ' + _key + '_' + str(round(cell_number_dist2_pre[_key], 4))
                log_file.write("mae_cls2:{}\nmse_cls2:{}\ncount_err_cls2:{}\ncnt_pre2:{}  \n\n".format(mae_cls2, mse_cls2, pre_cls2,pre_cnt2))

            if writer is not None:
                with open(run_log_name, "a") as log_file:
                    log_file.write("metric/mae1@{}: {}".format(step, result[0]))
                    log_file.write("metric/mse1@{}: {}".format(step, result[1]))
                    log_file.write("metric/count_err1@{}: {}".format(step, result[1]))
                    log_file.write("metric/acc@{}: {}".format(step, result[10]))

                    log_file.write("metric/mae2@{}: {}".format(step, result[0]))
                    log_file.write("metric/mse2@{}: {}".format(step, result[1]))
                    log_file.write("metric/count_err2@{}: {}".format(step, result[1]))

                writer.add_scalar('metric/mae1', result[0], step)
                writer.add_scalar('metric/mse1', result[1], step)
                writer.add_scalar('metric/count_err2', result[2], step)

                writer.add_scalar('metric/mae2', result[6], step)
                writer.add_scalar('metric/mse2', result[7], step)
                writer.add_scalar('metric/count_err2', result[12], step)

                writer.add_scalar('metric/acc1', result[10], step)
                step += 1

            if abs(np.min(mae) - result[0]) < 0.01:
                checkpoint_best_path = os.path.join(dir_checkpoints_dir, 'best_mae.pth')
                torch.save({
                    'model': model_without_ddp.state_dict(),
                }, checkpoint_best_path)
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))

if __name__ == '__main__':
    parser = argparse.ArgumentParser('training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
