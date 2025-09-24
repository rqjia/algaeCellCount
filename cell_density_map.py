import numpy as np
import json
from PIL import Image
from sklearn.neighbors import NearestNeighbors
from scipy.ndimage import filters
import torch.nn.functional as F
import torch
import cv2
# 变换坐标
def transform_coordinates(coordinates, scale):
    return [int(coord * scale) for coord in coordinates]
    # if is_upsample:
    #     return [int(coord // scale) for coord in coordinates]
    # else:
    #     return [int(coord * scale) for coord in coordinates]

def get_cell_points(cell_label_path):
    with open(cell_label_path, 'r') as f:
        cell_json_data = json.load(f)
    points_list = cell_json_data['points']
    return points_list

def cell_points_pad(cell_points, left_right, up_down):
    new_cell_points = []
    for loc in cell_points:
        x = loc[0]
        y = loc[1]
        new_cell_points.append([x + left_right, y + up_down])
    return new_cell_points

def generate_gaussian_sigma_by_distance(image_shape, points, beta=0.3):
    sigma = []
    h, w = image_shape
    # 遍历每个人头位置
    for i, (x, y) in enumerate(points):
        x = int(min(max(x, 0), w - 1))  # 确保坐标在图像范围内
        y = int(min(max(y, 0), h - 1))
        # 计算当前人头到最近邻的距离
        distances = np.sqrt((x - np.array([p[0] for p in points]))**2 + (y - np.array([p[1] for p in points]))**2)
        distances = np.sort(distances)  # 按距离排序
        if len(distances) > 1:
            sigma.append(beta * distances[1])  # 使用最近邻距离确定高斯核大小
        else:
            sigma.append(beta * 10)  # 如果没有其他点，使用默认值
    if len(sigma) < 1:
        sigma.append(4)
    print(sigma)
    return np.mean(sigma)

def calculate_slope(points):
    """
    计算点集的直线斜率
    :param points: 点集，格式为 [(x1, y1), (x2, y2), ...]
    :return: 斜率
    """
    if len(points) < 1:
        return 0
    points = np.array(points)
    x = points[:, 0]  # 提取 x 坐标
    y = points[:, 1]  # 提取 y 坐标
    # 计算斜率和截距
    n = len(points)
    slope = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / (n * np.sum(x**2) - np.sum(x)**2 + 0.00001)
    return slope

def slope_to_angle(slope):
    """
    将斜率转换为旋转角度
    :param slope: 直线的斜率
    :return: 旋转角度（以度为单位）
    """
    # 计算弧度
    angle_radians = np.arctan(slope)
    # 将弧度转换为角度
    angle_degrees = np.degrees(angle_radians)
    return angle_degrees


def get_cell_cls(image_size, cell_points, is_warp=True):
    w, h = image_size
    # 短边决定是否为上采样，若短边小于224,则是上采样，否则为下采样
    if is_warp:
        ratio_hw = h / w
        scale = cell_label_size[0] / w
        if ratio_hw < 1:
            scale = cell_label_size[1] / h
        h = cell_label_size[0]
        w = cell_label_size[1]
    # 密度图
    label_cell_map = np.zeros(shape=(h,w))
    for loc in cell_points:
        if is_warp:
            loc = transform_coordinates(loc, scale)
        x = min(abs(int(loc[1])),int(w))  # 头部坐标
        y = min(abs(int(loc[0])),int(h))  # 防止越界
        label_cell_map[y, x] = 1
    return cell_points

#get_cell_density_anisotropic_gaussian(cls, (original_width_pad_, original_height_pad_), cell_points1, is_warp=True, cell_label_size=cell_label_size, algae_type=algae_type)
def get_cell_density_anisotropic_gaussian(image_size, cell_points, is_warp = False, cell_label_size = None, algae_type = 0):
    w, h = image_size
    # 短边决定是否为上采样，若短边小于224,则是上采样，否则为下采样
    if is_warp:
        ratio_hw = h / w
        scale = cell_label_size[0] / w
        if ratio_hw < 1:
            scale = cell_label_size[1] / h
        h = cell_label_size[0]
        w = cell_label_size[1]
    # 密度图
    label_cell_cls = np.zeros(shape=(h,w))
    for loc in cell_points:
        if is_warp:
            loc = transform_coordinates(loc, scale)
        x = min(abs(int(loc[1])),int(w))  # 头部坐标
        y = min(abs(int(loc[0])),int(h))  # 防止越界
        label_cell_cls[y, x] = 1

    alpha = 0.3
    k = 3
    sigma = int(generate_gaussian_sigma_by_distance(image_size, cell_points, alpha))
    if sigma > 20:
        sigma = 20
    if algae_type == 0:
        sigma_x = sigma
        sigma_y = sigma
        angle = 0
        size_x = 2*k*sigma_x + 1
        size_y = 2*k*sigma_x + 1
    elif algae_type == 1:
        sigma_x = sigma
        sigma_y = int(sigma/2+0.5)
        angle = calculate_slope(cell_points)
        angle = slope_to_angle(angle)
        size_x = 2*k*sigma_x + 1
        size_y = 2*k*sigma_y + 1
    else:
        sigma_x = sigma
        sigma_y = sigma*2
        angle = calculate_slope(cell_points)
        angle = slope_to_angle(angle)
        size_x = 2*k*sigma_x + 1
        size_y = 2*k*sigma_y + 1
    size = (size_x, size_y) # 45 45
    # angle = 0
    # print(angle)
    theta = np.deg2rad(angle)  # 30度
    print('algae_type:' + str(algae_type) + ' size: ' + str(size) + ' sigma_x: ' + str(sigma_x) + ' sigma_y: ' + str(sigma_y) + ' theta: ' + str(theta))

    # 生成滤波器
    # kernel = anisotropic_gaussian_kernel(size, sigma_x, sigma_y, theta)
    kernel = anisotropic_gaussian_kernel((25, 25), 4, 4, 0)  #2*k*sigma_x + 1, k=3,sigma=4
    label_cell_map = torch.tensor(label_cell_cls, dtype=torch.float32)
    kernel = torch.tensor(kernel, dtype=torch.float32)
    label_cell_map = label_cell_map.unsqueeze(0).unsqueeze(0)
    kernel = kernel.unsqueeze(0).unsqueeze(0)
    padding = (kernel.shape[2] // 2, kernel.shape[3] // 2)
    result = F.conv2d(label_cell_map, kernel, stride=1, padding=padding).squeeze().numpy()
    return result, label_cell_cls

def anisotropic_gaussian_kernel(size, sigma_x, sigma_y, theta):
    """
    生成各向异性高斯核
    :param size: 核的尺寸 (height, width)，通常为奇数
    :param sigma_x: 主方向的标准差
    :param sigma_y: 垂直主方向的标准差
    :param theta: 主方向的旋转角度（弧度）
    :return: 各向异性高斯核
    """
    m, n = size
    y, x = np.meshgrid(np.linspace(-m//2, m//2, m), np.linspace(-n//2, n//2, n))
    # 旋转坐标系
    x_rot = x * np.cos(theta) + y * np.sin(theta)
    y_rot = -x * np.sin(theta) + y * np.cos(theta)
    # 各向异性高斯函数
    G = np.exp(-0.5 * ((x_rot**2) / sigma_x**2 + (y_rot**2) / sigma_y**2))
    # 归一化
    G /= np.sum(G)
    return G

def anisotropic_gaussian_kernel_(size, sigma_x, sigma_y, theta=0):
    # 创建网格坐标
    m, n = size
    x, y = np.meshgrid(np.linspace(-m//2, m//2, m), np.linspace(-n//2, n//2, n))
    # 旋转坐标系
    x_rot = x * np.cos(theta) - y * np.sin(theta)
    y_rot = x * np.sin(theta) + y * np.cos(theta)
    # 计算高斯核
    kernel = np.exp(-0.*5 * (x_rot**2 / sigma_x**2 + y_rot*2 / sigma_y**2))
    kernel /= np.sum(kernel)  # 归一化
    return kernel

def gaussian_filter_density(gt):
    pts = np.array(list(zip(np.nonzero(gt)[1], np.nonzero(gt)[0])))
    neighbors = NearestNeighbors(n_neighbors=1, algorithm='kd_tree', leaf_size=1200)
    neighbors.fit(pts.copy())
    density = np.zeros(gt.shape, dtype=np.float32)

    try:
        distances, _ = neighbors.kneighbors()
        type(distances)
        sigmas = distances.sum(axis=1) * 0.3
        # print(sigmas)
    except:
        # print('error')
        sigmas = [5]
    for i in range(len(pts)):
        pt = pts[i]
        pt2d = np.zeros(shape=gt.shape, dtype=np.float32)
        pt2d[pt[1]][pt[0]] = 1
        density += filters.gaussian_filter(pt2d, sigmas[i], mode='constant')
    return density

def fspecial(ksize_x=5, ksize_y = 5, sigma_x=4, sigma_y=4):
    # 返回大小为(ksize,ksize)的二维高斯滤波器核矩阵
    # 完全等价于matlab中的fspecial('Gaussian',[ksize, ksize],sigma);
    kx = cv2.getGaussianKernel(ksize_x, sigma_x)
    ky = cv2.getGaussianKernel(ksize_y, sigma_y)
    return np.multiply(kx,np.transpose(ky))

def get_cell_density_map(image_size, cell_points, is_warp = False, cell_label_size = None):
    w, h = image_size
    # 短边决定是否为上采样，若短边小于224,则是上采样，否则为下采样
    if is_warp:
        ratio_hw = h / w
        scale = cell_label_size[0] / w
        if ratio_hw < 1:
            scale = cell_label_size[1] / h
        h = cell_label_size[0]
        w = cell_label_size[1]
    # 密度图
    label_cell_map = np.zeros(shape=(h,w))
    for loc in cell_points:
        if is_warp:
            loc = transform_coordinates(loc, scale)
        f_size_1 = 45 #45
        f_size_2 = 45 #45
        sigma = 4 #4.0
        H = fspecial(f_size_1,f_size_2, sigma)
        x = min(abs(int(loc[1])),int(w))  # 头部坐标
        y = min(abs(int(loc[0])),int(h))  # 防止越界

        # 邻域的对角 考虑选择 (x1,y1) 到 (x2,y2) 区域
        x1 = x - f_size_1/2 ; y1 = y - f_size_1/2
        x2 = x + f_size_2/2 ; y2 = y + f_size_2/2
        dfx1 = 0; dfy1 = 0; dfx2 = 0; dfy2 = 0  # 偏移
        change_H = False

        if x1 < 0 :
            # 左上角在图像外了
            dfx1 = abs(x1) # 偏移量就是它的绝对值
            x1 = 0 # 左上角直接置零，源码中是1，因为matlab矩阵索引从0开始
            change_H = True
        if y1 < 0:
            dfy1 = abs(y1)
            y1 = 0
            change_H = True
        if x2 > w:
            dfx2 = x2 - w
            x2 =w-1  # 右下角超出，那么直接是最后一行/列，索引值是h-1和w-1
            change_H =True
        if y2 > h:
            dfy2 = y2 -h
            y2 = h-1
            change_H =True
        x1h = 1+dfx1
        y1h = 1 + dfy1
        x2h = f_size_2 - dfx2 # x2h-x1h +1 = f_size - dfx2 - dfx1  其中dfx2+dfx1
        y2h = f_size_2 - dfy2 # y2h-y1h +1 =  f_size - dfy2 -1 - dfy1 +1 = f_size - dfy2 - dfy1
        if change_H:
            H = fspecial(int(y2h-y1h+1), int(x2h-x1h+1), sigma)
        label_cell_map[int(y1):int(y2), int(x1):int(x2)] = label_cell_map[int(y1):int(y2), int(x1):int(x2)] + H
    return label_cell_map

def demo():
    import matplotlib.pyplot as plt

    algae_names = ['Aphanizomenon_sp', 'Aulacoseira_pusilla', 'Aulacoseira_sp', 'Coelastrum_sp', 'Crucigenia_rectangularis',
                   'Crucigenia_tetrapedia', 'Desmodesmus_quadricauda',  'Dolichospermum_sp', 'Merismopedia_sp', 'Microcystis_sp', 'Pandorina_sp',
                   'Pediastrum_duplex', 'Planctonema_sp', 'Pseudanabaena_sp', 'Scenedesmus_bijugus','Skeletonema_sp','Tetradesmus_sp']
    algae_type = [0,1,1,0,0,0,2,0,0,0,0,0,1,1,2,1,1]
    idx = 8
    root = 'D:/03data/database/map/' + algae_names[idx] + '/image/'
    import os
    imgs = os.listdir(root)

    _tmp = -2
    for idx in range(len(imgs)):
        _tmp += 2
        image_path = root + imgs[idx]
        cell_label_path = image_path.replace('image','anno_json').replace('.jpg', '.json')
        img = Image.open(image_path).convert("RGB")
        img = np.array(img)
        h,w,_ = img.shape
        image_size=(w,h)
        with open(cell_label_path, 'r') as f:
            cell_json_data = json.load(f)
        cell_points = get_cell_points(cell_label_path)
        labels = np.zeros(shape=(h,w))
        for _loc in cell_points:
            x = min(abs(int(_loc[1])),int(w))
            y = min(abs(int(_loc[0])),int(h))
            labels[y, x] = 1
        # labels_gaussian = gaussian_filter_density(labels)
        # labels_gaussian = get_cell_density_map(image_size, cell_points, is_warp = False, cell_label_size = None)
        # labels_gaussian = get_cell_density_map_auto(image_size, cell_points, is_warp = False, cell_label_size = None)
        labels_gaussian = get_cell_density_anisotropic_gaussian(image_size, cell_points, is_warp = False, cell_label_size = None)
        print(np.sum(labels_gaussian))
        _num = idx % 6
        plt.subplot(6,3,_num + _tmp +1)
        plt.imshow(img)
        plt.subplot(6,3,_num + _tmp +2)
        plt.imshow(labels, cmap='jet')
        plt.axis('off')
        plt.subplot(6,3,_num + _tmp +3)
        plt.imshow(labels_gaussian, cmap='jet')
        plt.axis('off')
        if ((idx+1) % 6 == 0) and (idx > 0):
            plt.show()
            _tmp = -2

if __name__ == '__main__':
    demo()
