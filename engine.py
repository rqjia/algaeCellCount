
import math
import os
import sys
from typing import Iterable

import torch
import csv
import util.misc as utils
from util.misc import NestedTensor
import numpy as np
import time
import torchvision.transforms as standard_transforms
import cv2

class DeNormalize(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        for t, m, s in zip(tensor, self.mean, self.std):
            t.mul_(s).add_(m)
        return tensor

def vis(samples, targets, pred, vis_dir, des=None):
    '''
    samples -> tensor: [batch, 3, H, W]
    targets -> list of dict: [{'points':[], 'image_id': str}]
    pred -> list: [num_preds, 2]
    '''
    gts = [t['point'].tolist() for t in targets]

    pil_to_tensor = standard_transforms.ToTensor()

    restore_transform = standard_transforms.Compose([
        DeNormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        standard_transforms.ToPILImage()
    ])
    # draw one by one
    for idx in range(samples.shape[0]):
        sample = restore_transform(samples[idx])
        sample = pil_to_tensor(sample.convert('RGB')).numpy() * 255
        sample_gt = sample.transpose([1, 2, 0])[:, :, ::-1].astype(np.uint8).copy()
        sample_pred = sample.transpose([1, 2, 0])[:, :, ::-1].astype(np.uint8).copy()

        max_len = np.max(sample_gt.shape)

        size = 2
        # draw gt
        for t in gts[idx]:
            sample_gt = cv2.circle(sample_gt, (int(t[0]), int(t[1])), size, (0, 255, 0), -1)
        # draw predictions
        for p in pred[idx]:
            sample_pred = cv2.circle(sample_pred, (int(p[0]), int(p[1])), size, (0, 0, 255), -1)

        name = targets[idx]['image_id']
        # save the visualized images
        if des is not None:
            cv2.imwrite(os.path.join(vis_dir, '{}_{}_gt_{}_pred_{}_gt.jpg'.format(int(name), 
                                                des, len(gts[idx]), len(pred[idx]))), sample_gt)
            cv2.imwrite(os.path.join(vis_dir, '{}_{}_gt_{}_pred_{}_pred.jpg'.format(int(name), 
                                                des, len(gts[idx]), len(pred[idx]))), sample_pred)
        else:
            cv2.imwrite(
                os.path.join(vis_dir, '{}_gt_{}_pred_{}_gt.jpg'.format(int(name), len(gts[idx]), len(pred[idx]))),
                sample_gt)
            cv2.imwrite(
                os.path.join(vis_dir, '{}_gt_{}_pred_{}_pred.jpg'.format(int(name), len(gts[idx]), len(pred[idx]))),
                sample_pred)

# the training routine
def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0):
    model.train()
    criterion.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    # iterate all training samples
    acc = 0

    for _samples, _targets,_ in data_loader:
        samples = _samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in _targets]
        outputs = model(samples)
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict

        # loss_cls = loss_cls_function(outputs['pred_cls'], label_cls)
        # # weight_dict['loss_cls'] = loss_cls
        # loss_dict['loss_cls'] = loss_cls

        # weight_dict = {'loss_loc_cls': 1, 'loss_cell_map': 0.01, 'loss_algae_cls': 1, 'loss_cell_number':0}
        # losses = ['loss_loc_cls', 'loss_cell_map', 'loss_algae_cls', 'loss_cell_number']
        weight_dict_cell = {'loss_cell_map': 0}  # 计数分支
        weight_dict_cls = {'loss_algae_cls': 0}  # 识别分支
        if epoch % 2 == 0:  # 计数损失
            losses = sum(loss_dict[k] * weight_dict[k] for k in weight_dict_cell.keys() if k in weight_dict)  # 用于梯度下降
        else:#分类损失
            losses = sum(loss_dict[k] * weight_dict[k] for k in weight_dict_cls.keys() if k in weight_dict)  # 用于梯度下降
        # reduce all losses
        loss_dict_reduced = utils.reduce_dict(loss_dict)

        # loss_dict_reduced_unscaled = {f'{k}_unscaled': v
        #                               for k, v in loss_dict_reduced.items()} # 打印原始损失
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}  # 打印加权后的损失

        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values()) # 计算总的损失
        loss_value = losses_reduced_scaled.item()  # 打印总损失
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)
        # backward
        optimizer.zero_grad()
        losses.backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()
        # update logger
        # metric_logger.update(loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled)
        metric_logger.update(loss=loss_value, **loss_dict_reduced_scaled)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

def confusion_matrix(preds, labels, conf_matrix):
    for p, t in zip(preds, labels):
        conf_matrix[t, p] += 1
    return conf_matrix

def count_error(pred_cell_number, tgt_cnt, maes,mses, maes_cls, mses_cls, count_precision, count_precision_cls,tgt_cls,cell_number_dist):
    mae = abs(pred_cell_number - tgt_cnt)
    mse = (pred_cell_number - tgt_cnt) * (pred_cell_number - tgt_cnt)


    for _idx in range(len(mse)):
        maes.append(float(mae[_idx]))
        mses.append(float(mse[_idx]))
        count_precision.append(float(mae[_idx]) / tgt_cnt[_idx].item())
        _label = tgt_cls[_idx]
        # key:tgt_cls, val:[tgt_cnt, pred_cell_number]
        cell_number_dist[str(int(_label.item()))] = [x + y for x, y in zip(cell_number_dist[str(int(_label.item()))], [tgt_cnt[_idx].item(), pred_cell_number[_idx].item()])]

        try:
            maes_cls[str(int(_label.item()))].append(float(mae[_idx]))
        except:
            maes_cls[str(int(_label.item()))] = [float(mae[_idx])]

        try:
            mses_cls[str(int(_label.item()))].append(float(mse[_idx]))
        except:
            mses_cls[str(int(_label.item()))] = [float(mse[_idx])]

        try:
            count_precision_cls[str(int(_label.item()))].append(float(count_precision[-1]))
        except:
            count_precision_cls[str(int(_label.item()))] = [float(count_precision[-1])]
    return maes_cls, mses_cls, count_precision_cls

# the inference routine
@torch.no_grad()
def evaluate_crowd_no_overlap(model, data_loader, device, num_cls=None, dir_save_res = None):
    cell_map = 'cell_map'
    cell_cls = 'cell_cls'
    if dir_save_res is not None:
        if os.path.isdir(dir_save_res) is False:
            os.mkdir(dir_save_res)
        if os.path.isdir(dir_save_res + cell_cls) is False:
            os.mkdir(dir_save_res + cell_cls)
        if os.path.isdir(dir_save_res + cell_map) is False:
            os.mkdir(dir_save_res + cell_map)
        dir_cell_map = dir_save_res + cell_map
        dir_cell_cls = dir_save_res + cell_cls
    model.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))

    if num_cls is None:
        num_target = 18
    else:
        num_target = num_cls
    acc = 0.0  # accumulate accurate number / epoch
    conf_matrix = torch.zeros(num_target, num_target)
    val_num = 0

    maes2 = []
    mses2 = []
    maes_cls2 = {}
    mses_cls2 = {}

    maes1 = []
    mses1 = []
    maes_cls1 = {}
    mses_cls1 = {}

    count_precision1 = []
    count_precision_cls1 = {}
    count_precision2 = []
    count_precision_cls2 = {}

    cell_number_dist1 = {}  # key:tgt_cls, val:[tgt_cnt, pred_cell_number]
    cell_number_dist2 = {}  # key:tgt_cls, val:[tgt_cnt, pred_cell_number]
    for _idx in range(num_target):
        cell_number_dist1[str(_idx)] = [0.0, 0.0]
        cell_number_dist2[str(_idx)] = [0.0, 0.0]
    cls_err_files=[]
    for samples, _targets, _image_files in data_loader:
        val_num += len(samples)
        samples = samples.to(device)
        outputs = model(samples)

        tgt_cell_map = torch.stack([v["cell_map"] for v in _targets])  # batch_size, h,w
        tgt_cls = torch.cat([v["cls"] for v in _targets]).long()
        # 分类
        predict_y = torch.max(outputs['pred_algae_cls'], dim=1)[1]
        conf_matrix = confusion_matrix(predict_y, tgt_cls, conf_matrix)
        acc += torch.eq(predict_y, tgt_cls.to(device)).sum().item()
        # 计数
        pred_cell_map = outputs['pred_cell_map'] # 密度图与位置点乘后求和
        pred_cell_number1 = torch.sum(pred_cell_map, dim=[1,2])  # 密度图直接求和
        pred_cell_number2 = outputs['pred_cell_number']

        # pred_cell_number = pred_cell_number2
        tgt_cnt = torch.sum(tgt_cell_map, dim=[1,2]).to(pred_cell_map.device)  # 人工标注的细胞数
        maes_cls1, mses_cls1, count_precision_cls1 = count_error(pred_cell_number1, tgt_cnt, maes1,mses1, maes_cls1, mses_cls1, count_precision1,count_precision_cls1, tgt_cls, cell_number_dist1)
        maes_cls2, mses_cls2, count_precision_cls2 = count_error(pred_cell_number2, tgt_cnt, maes2,mses2, maes_cls2, mses_cls2, count_precision2,count_precision_cls2, tgt_cls,cell_number_dist2)

        if dir_save_res is not None:
            if predict_y[0].item() != tgt_cls[0].item():
                # print(str(tgt_cls[0].item()))
                # print(str(predict_y[0].item()))
                # print(str(_image_files[0]).split('/')[-1])
                print(str(tgt_cls[0].item()) + '_' + str(predict_y[0].item()) + '_' + str(_image_files[0]).split('/')[-1])
                cls_err_files.append(str(tgt_cls[0].item()) + '_' + str(predict_y[0].item()) + '_' + str(_image_files[0]).split('/')[-1])
            # 预测结果数据保存为.csv格式
            # 保存cell_map
            _file_name = _image_files[0].name.replace('.jpg', '.csv')
            np_array = pred_cell_map[0].cpu().numpy()  # out_cell_map = out_cell_map.view(batch_size, width, height)
            np.savetxt(dir_cell_map + '/' + _file_name, np_array, delimiter=",")
            # 保存cell_cls
            predicted_loc_cls = outputs['predicted_loc_cls']
            np_array = predicted_loc_cls[0].cpu().numpy()  # out_cell_map = out_cell_map.view(batch_size, width, height)
            np.savetxt(dir_cell_cls + '/' + _file_name, np_array, delimiter=",")
    # print(cell_number_dist1)
    # print(cell_number_dist2)
    if dir_save_res is not None:
        # np.savetxt(dir_save_res + 'error_cls.csv', np.array(cls_err_files), delimiter=",")
        with open(dir_save_res + 'error_cls.csv', 'w') as f:
            for s in cls_err_files:
                f.write(s + '\n')
    val_accurate = acc / val_num
    # calc MAE, MSE
    mae1 = np.mean(maes1)
    mse1 = np.sqrt(np.mean(mses1))
    for _key in maes_cls1.keys():
        maes_cls1[_key] = np.mean(maes_cls1[_key])
        mses_cls1[_key] = np.sqrt(np.mean(mses_cls1[_key]))

    mae2 = np.mean(maes2)
    mse2 = np.sqrt(np.mean(mses2))
    for _key in maes_cls2.keys():
        maes_cls2[_key] = np.mean(maes_cls2[_key])
        mses_cls2[_key] = np.sqrt(np.mean(mses_cls2[_key]))

    count_precision1 = np.mean(count_precision1)
    for _key in count_precision_cls1.keys():
        count_precision_cls1[_key] = np.mean(count_precision_cls1[_key])
    count_precision2 = np.mean(count_precision2)
    for _key in count_precision_cls2.keys():
        count_precision_cls2[_key] = np.mean(count_precision_cls2[_key])

    maes_cls1 = dict(sorted(maes_cls1.items(), key=lambda item: int(item[0])))
    mses_cls1 = dict(sorted(mses_cls1.items(), key=lambda item: int(item[0])))
    count_precision_cls1 = dict(sorted(count_precision_cls1.items(), key=lambda item: int(item[0])))

    maes_cls2 = dict(sorted(maes_cls2.items(), key=lambda item: int(item[0])))
    mses_cls2 = dict(sorted(mses_cls2.items(), key=lambda item: int(item[0])))
    count_precision_cls2 = dict(sorted(count_precision_cls2.items(), key=lambda item: int(item[0])))


    # 每个类别总的计数准确率
    cell_number_dist1_pre = {}  # key:tgt_cls, val:[tgt_cnt, pred_cell_number]
    for _key in cell_number_dist1.keys():
        _tgt_pred_cnt = cell_number_dist1[_key]
        cell_number_dist1_pre[_key] = 1 - abs(float(_tgt_pred_cnt[0] - _tgt_pred_cnt[1]) / _tgt_pred_cnt[0])

    cell_number_dist2_pre = {}  # key:tgt_cls, val:[tgt_cnt, pred_cell_number]
    for _key in cell_number_dist2.keys():
        _tgt_pred_cnt = cell_number_dist2[_key]
        cell_number_dist2_pre[_key] = 1 - abs(float(_tgt_pred_cnt[0] - _tgt_pred_cnt[1]) / _tgt_pred_cnt[0])

    return mae1, mse1, val_accurate, maes_cls1, mses_cls1, conf_matrix, mae2, mse2,maes_cls2, mses_cls2, count_precision1, count_precision_cls1,count_precision2,count_precision_cls2,cell_number_dist1_pre,cell_number_dist2_pre
