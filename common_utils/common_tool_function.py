# -*- coding: utf-8 -*-
# @Time    : 05-08-2024 16:08
# @Author  : snow
# @FileName: common_tool_function.py
# @Software: PyCharm

from datetime import datetime
import os

def _get_param_name(params):
    return params.get('parameter_name_with_lambda', params.get('parameter_name', 'unknown_params'))

def save_3d_values_by_axes(time_step, params, current_grids, decimal_point=None):
    current_date = datetime.now().strftime("%Y-%m-%d")
    base_dir = os.path.join(
        params['base_path'], 'solver_result', params['model_name'], 'grid_value',
        current_date, _get_param_name(params))
    dec = decimal_point if decimal_point is not None else params.get('decimal_point', 6)
    save_path_z = os.path.join(base_dir, 'by_z')
    print_3d_grid_value_to_file_by_z(params, current_grids, time_step, save_path_z, dec)
    return base_dir

def print_3d_grid_value_to_file_by_z(params, current_grids, t, save_path, decimal_point):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    actual_running_time = t * params['dt']
    filename = os.path.join(save_path, f'grid_values_time_{actual_running_time:.2f}s.txt')
    with open(filename, 'w') as file:
        file.write(f"----------------running time {actual_running_time} seconds----------------\n")
        file.write(f"Dimensions: {current_grids.shape[0]} x {current_grids.shape[1]} x {current_grids.shape[2]}\n\n")
        for z in range(current_grids.shape[0]):
            file.write(f"=== Z-Layer {z} ===\n")
            for y in range(current_grids.shape[1]):
                row_values = [f"{current_grids[z, y, x]:.{decimal_point}f}" for x in range(current_grids.shape[2])]
                file.write(" ".join(row_values) + "\n")
            file.write("\n")
