import os
import random
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image,ImageDraw
from PIL import ImageOps
from typing import Any, Callable, Optional, Tuple
from torchvision.datasets.utils import verify_str_arg
from pathlib import Path
import PIL.Image
import cv2
from cell_density_map import *
import csv



class Algal(Dataset):
    def __init__(
            self,
            root: str,
            split: str = "train",
            transform: Optional[Callable] = None,
            target_transform: Optional[Callable] = None,
            cell_transform = None,
            transform2 = None,
            download: bool = False,
            train=False, patch=False, flip=False, image_size=224
    ) -> None:
        self.transform = transform
        self._debug = False
        self.root = root
        self._image_size = 128
        self._cell_transform = cell_transform
        self.train = train
        self.patch = patch
        self.flip = flip
        self._transform2 = transform2
        self._split = verify_str_arg(split, "split", ("train", "val", "test"))
        self._base_folder = Path(self.root)
        self._images_folder = self._base_folder / "images"
        self._cell_density_folder = self._base_folder / "anno_json"
        self._cell_ground_truth_folder = self._base_folder / 'gt_s' #gt_auto_kernel gt_anisotropic_gaussian gt_s
        self._cell_ground_cls_folder = self._base_folder / 'gt_cls_s'
        self._cell_ground_truth_dist = {}
        self._labels_file = self._base_folder / 'label.txt'
        self._algae_types = [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
        # self._algae_types = [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
        if os.path.exists(self._cell_ground_truth_folder) is False:
            os.mkdir(self._cell_ground_truth_folder)
        if os.path.exists(self._cell_ground_cls_folder) is False:
            os.mkdir(self._cell_ground_cls_folder)
        # self._labels = []
        self._image_files = []
        # image, label
        self._labels = []
        self._image_files = []
        self._cell_density_maps = []
        #D:\03data\database\algae\train\labels.txt
        with open(self._labels_file, 'r') as f:
            data = f.read()
            datas = data.split('\n')
            for _r in datas:
                img_info = _r.split(',')
                if len(img_info) < 2:
                    continue
                if os.path.exists(self._images_folder / img_info[0]) is False:
                    continue
                self._image_files.append(self._images_folder / img_info[0])
                self._cell_density_maps.append(self._cell_density_folder / (img_info[0].replace('.jpg', '.json')))
                self._labels.append((int(img_info[1])))

    def get_number_of_class(self):
        count_dist = {}
        for _label in self._labels:
            count_dist[str(_label)] = '1'
        return len(count_dist)

    def __len__(self):
        return len(self._image_files)

    def get_file_name(self, idx):
        return self._image_files[idx]

    def transform_coordinates(self, coordinates, scale):
        return [int(coord * scale) for coord in coordinates]

    def generate_gt(self, file_idx):
        image_file, cell_density_json, cls = self._image_files[file_idx], self._cell_density_maps[file_idx], self._labels[file_idx]
        algae_type = self._algae_types[self._labels[file_idx]]
        image = PIL.Image.open(image_file).convert("RGB")
        original_width, original_height = image.size
        delta_len_ori = original_height - original_width
        left_right = 0
        up_down = 0
        if delta_len_ori > 0:
            left_right = int(delta_len_ori/2)
        if delta_len_ori < 0:
            up_down = int(-delta_len_ori/2)
        # 将图像长边与短边的长度统一
        image_pad = ImageOps.expand(image, (left_right, up_down),fill=(189, 188, 187))
        original_width_pad, original_height_pad = image_pad.size
        img_s = original_width_pad
        if original_height_pad < original_width_pad:
            img_s = original_height_pad
        image_pad = image_pad.crop((0, 0, img_s, img_s))
        original_width_pad_, original_height_pad_ = image_pad.size
        cell_points = get_cell_points(cell_density_json)
        cell_points1 = cell_points_pad(cell_points, up_down, left_right)
        img = image_pad
        if self.transform:
            img = self.transform(image_pad)  # 图像resize至256
        shape_trans = img.size()
        cell_label_size = [shape_trans[1], shape_trans[2]]
        label_cell_map, label_cell_cls = get_cell_density_anisotropic_gaussian((original_width_pad_, original_height_pad_), cell_points1, is_warp=True, cell_label_size=cell_label_size, algae_type=algae_type)
        # label_cell_map = get_cell_density_map((original_width_pad_, original_height_pad_), cell_points1, is_warp = True, cell_label_size = cell_label_size)
        csv_data_file = self._cell_ground_truth_folder / image_file.name.replace('.jpg', '.csv')
        with open(csv_data_file, mode="w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerows(label_cell_map)

        csv_cell_cls_file = self._cell_ground_cls_folder / image_file.name.replace('.jpg', '.csv')
        with open(csv_cell_cls_file, mode="w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerows(label_cell_cls)

    def generate_ground_truth(self):
        for _file_id in range(len(self._image_files)):
            self.generate_gt(_file_id)

    def get_label_cell_map(self, idx):
        try:
            gt = self._cell_ground_truth_dist[str(idx)]
        except:
            image_file, cell_density_json, cls = self._image_files[idx], self._cell_density_maps[idx], self._labels[idx]
            csv_data_file = self._cell_ground_truth_folder / image_file.name.replace('.jpg', '.csv')
            float_array = []
            with open(csv_data_file, mode="r", encoding="utf-8") as file:
                reader = csv.reader(file)
                for row in reader:
                    float_row = [float(value) for value in row]
                    float_array.append(float_row)
            gt = np.array(float_array)
            self._cell_ground_truth_dist[str(idx)] = gt

        return gt

    def __getitem__(self, idx):
        image_file, cell_density_json, cls = self._image_files[idx], self._cell_density_maps[idx], self._labels[idx]
        image = PIL.Image.open(image_file).convert("RGB")
        original_width, original_height = image.size
        delta_len_ori = original_height - original_width
        left_right = 0
        up_down = 0
        if delta_len_ori > 0:
            left_right = int(delta_len_ori/2)
        if delta_len_ori < 0:
            up_down = int(-delta_len_ori/2)
        # 将图像长边与短边的长度统一
        image_pad = ImageOps.expand(image, (left_right, up_down),fill=(189, 188, 187))
        original_width_pad, original_height_pad = image_pad.size
        img_s = original_width_pad
        if original_height_pad < original_width_pad:
            img_s = original_height_pad
        image_pad = image_pad.crop((0, 0, img_s, img_s))
    
        img = image_pad
        if self.transform:
            img = self.transform(image_pad)# 图像resize至256
        label_cell_map = self.get_label_cell_map(idx)
        img = torch.Tensor(img)

        target = {}
        # 位置
        h = int(label_cell_map.shape[1]/8)
        w = int(label_cell_map.shape[0]/8)
        label_loc_cls_resize = np.zeros(shape=(h,w))

        label_cell_map_resize = cv2.resize(label_cell_map, (h, w), interpolation = cv2.INTER_CUBIC)*64

        lower_bound = 0.0000000000001
        upper_bound = 10.000
        indices = np.where((label_cell_map_resize >= lower_bound) & (label_cell_map_resize <= upper_bound))
        _row, _col = indices
        for _idx in range(len(_row)):
            label_loc_cls_resize[_row[_idx]][_col[_idx]] = 1

        target['cell_map'] = torch.Tensor(label_cell_map_resize)
        target['loc_cls'] = torch.Tensor(label_loc_cls_resize)
        target['cls'] = torch.Tensor([cls])
        if self._debug:
            target['cell_map_test'] = label_cell_map
        return img, target, image_file