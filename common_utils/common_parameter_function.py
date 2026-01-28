# -*- coding: utf-8 -*-
# @Time    : 05-08-2024 13:21
# @Author  : snow
# @FileName: common_parameter_function.py
# @Software: PyCharm

import numpy as np
import os

def gaussian_2d(x, y, sigma):
    return np.exp(-((x**2 + y**2) / (2.0 * sigma**2)))

def gaussian_3d(x, y, z, sigma):
    return np.exp(-(x ** 2 + y ** 2 + z ** 2) / (2 * sigma ** 2))

def initial_condition_gaussian_by_physical_length_dense_grid_lower_left(
        init_value_for_area, num_grids_per_axis, physical_length,
        center_initial_physical_length, gaussian_sigma, amplification_coefficient,
        margin_ratio=0):
    center_initial_num_grids_per_axis = num_grids_per_axis * center_initial_physical_length / physical_length
    center_initial_num_grids_per_axis = int(center_initial_num_grids_per_axis)
    initial_grids = [[init_value_for_area for _ in range(num_grids_per_axis)] for _ in range(num_grids_per_axis)]
    margin_grids = int(num_grids_per_axis * margin_ratio)
    start_x, start_y = num_grids_per_axis - 1 - margin_grids, margin_grids
    center_x, center_y = start_x - center_initial_num_grids_per_axis // 2, start_y + center_initial_num_grids_per_axis // 2
    gaussian_value_list = []
    for i in range(start_x, start_x - center_initial_num_grids_per_axis, -1):
        for j in range(start_y, start_y + center_initial_num_grids_per_axis):
            x_physical = (i - center_x) * (physical_length / num_grids_per_axis)
            y_physical = (j - center_y) * (physical_length / num_grids_per_axis)
            gaussian_value = gaussian_2d(x_physical, y_physical, gaussian_sigma) * amplification_coefficient
            initial_grids[i][j] = round(gaussian_value, 2)
            gaussian_value_list.append(gaussian_value)
    return initial_grids

def initial_condition_map_dense_to_coarse_grid_lower_left(
        init_value_for_area, dense_grids, coarse_grid_size, physical_length,
        center_initial_physical_length, save_path, decimal_point, method_name):
    dense_grid_size = len(dense_grids)
    scale_factor = dense_grid_size / coarse_grid_size
    coarse_grids = [[init_value_for_area for _ in range(coarse_grid_size)] for _ in range(coarse_grid_size)]
    center_initial_num_grids_per_axis = coarse_grid_size * center_initial_physical_length / physical_length
    center_initial_num_grids_per_axis = int(center_initial_num_grids_per_axis)
    start_x_dense, start_y_dense_index = dense_grid_size, 0
    start_x_coarse = round(start_x_dense / scale_factor)
    start_y_coarse_index = round(start_y_dense_index / scale_factor)
    end_x_coarse = start_x_coarse - center_initial_num_grids_per_axis + 1
    end_y_coarse_index = start_y_coarse_index + center_initial_num_grids_per_axis - 1
    for i in range(start_x_coarse, end_x_coarse - 1, -1):
        for j in range(start_y_coarse_index, end_y_coarse_index + 1):
            start_x = round(i * scale_factor)
            end_x = round((i - 1) * scale_factor)
            start_y = round(j * scale_factor)
            end_y = round((j + 1) * scale_factor)
            subgrid = [dense_grids[x][y] for x in range(end_x - 1, start_x) for y in range(start_y, end_y)]
            coarse_grids[i-1][j] = sum(subgrid) / len(subgrid)
    if method_name == 'fem':
        extended_size = coarse_grid_size + 2
        extended_coarse_grids = [[init_value_for_area for _ in range(extended_size)] for _ in range(extended_size)]
        for i in range(coarse_grid_size):
            for j in range(coarse_grid_size):
                extended_coarse_grids[i + 1][j + 1] = coarse_grids[i][j]
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        filename = os.path.join(save_path, 'initial_values_with_virtual_boundary.txt')
        with open(filename, 'w') as file:
            for row in extended_coarse_grids:
                file.write(" ".join(f"{value:.{decimal_point}f}" for value in row) + "\n")
        return extended_coarse_grids
    else:
        return coarse_grids

def gaussian_3d_anisotropic(x, y, z, sigma_x, sigma_y, sigma_z):
    import math
    exponent = -(x ** 2 / (2 * sigma_x ** 2) + y ** 2 / (2 * sigma_y ** 2) + z ** 2 / (2 * sigma_z ** 2))
    return math.exp(exponent)

def initial_condition_gaussian_3d_by_physical_length_dense_grid_lower_left_v2(
        init_value_for_volume,
        num_grids_xy,
        num_grids_z,
        physical_length_xy,
        physical_length_z,
        center_initial_physical_length_xy,
        center_initial_physical_length_z,
        gaussian_sigma_xy,
        gaussian_sigma_z,
        amplification_coefficient,
        margin_ratio=0):
    center_initial_num_grids_xy = int(num_grids_xy * center_initial_physical_length_xy / physical_length_xy)
    center_initial_num_grids_z = int(num_grids_z * center_initial_physical_length_z / physical_length_z)
    initial_grids = [[[init_value_for_volume for j in range(num_grids_xy)] for i in range(num_grids_xy)] for k in range(num_grids_z)]
    margin_grids_xy = int(num_grids_xy * margin_ratio)
    margin_grids_z = int(num_grids_z * margin_ratio)
    start_x, start_y, start_z = margin_grids_xy , margin_grids_xy, margin_grids_z
    center_x = start_x + center_initial_num_grids_xy // 2
    center_y = start_y + center_initial_num_grids_xy // 2
    center_z = start_z + center_initial_num_grids_z // 2
    dx = physical_length_xy / num_grids_xy
    dz = physical_length_z / num_grids_z
    gaussian_values = []
    for i in range(start_x, start_x + center_initial_num_grids_xy):
        for j in range(start_y, start_y + center_initial_num_grids_xy):
            for k in range(start_z, start_z + center_initial_num_grids_z):
                x_physical = (i - center_x) * dx
                y_physical = (j - center_y) * dx
                z_physical = (k - center_z) * dz
                gaussian_value = gaussian_3d_anisotropic(
                    x_physical, y_physical, z_physical,
                    gaussian_sigma_xy, gaussian_sigma_xy, gaussian_sigma_z
                ) * amplification_coefficient
                initial_grids[k][i][j] = round(gaussian_value, 2)
                gaussian_values.append(gaussian_value)
    return initial_grids
