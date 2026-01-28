# -*- coding: utf-8 -*-
# @Time    : 17-10-2024 13:43
# @Author  : snow
# @FileName: common_tool_function.py
# @Software: PyCharm
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '..'))
import random
import numpy as np
random.seed(0)

def solve_quadratic_equation_high_precision_method1(dt, h, lambda_f):
    dt = np.float128(dt)
    h = np.float128(h)
    lambda_f = np.float128(lambda_f)
    a = dt ** 2
    b = 2 * dt - h ** 2 / lambda_f
    c = np.float128(1.0)
    discriminant = b ** 2 - 4 * a * c
    if discriminant < 0:
        return None
    if b >= 0:
        root2 = (-b - np.sqrt(discriminant)) / (2 * a)
        root1 = c / (a * root2)
    else:
        root1 = (-b + np.sqrt(discriminant)) / (2 * a)
        root2 = c / (a * root1)
    return root1, root2

def calculate_coarse_from_finer(fdm_grids):
    length = len(fdm_grids)
    cbm_length = length // 2
    scale_factor = length / cbm_length
    cbm_grids = [[0 for _ in range(cbm_length)] for _ in range(cbm_length)]
    for i in range(cbm_length):
        for j in range(cbm_length):
            start_x = round(i * scale_factor)
            end_x = round((i + 1) * scale_factor)
            start_y = round(j * scale_factor)
            end_y = round((j + 1) * scale_factor)
            subgrid = [fdm_grids[x][y] for x in range(start_x, end_x) for y in range(start_y, end_y)]
            cbm_grids[i][j] = sum(subgrid) / len(subgrid)
    return cbm_grids

def select_best_initial_guess(dt, cell_length, r_f):
    roots_method1 = solve_quadratic_equation_high_precision_method1(dt, cell_length, r_f)
    if roots_method1 is None:
        root_method1 = r_f
    else:
        root_method1 = min(roots_method1[0], roots_method1[1])
    return root_method1

def calculate_rmse(prediction, baseline):
    return np.sqrt(np.mean((prediction - baseline) ** 2))
