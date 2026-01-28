# -*- coding: utf-8 -*-
# @Author  : snow
# @FileName: cbm_solver_3d.py
# @Software: PyCharm

import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '..'))
import numpy as np
import time
import copy
from datetime import datetime
from scipy.optimize import least_squares
from common_utils.common_parameter_function import (
    initial_condition_gaussian_3d_by_physical_length_dense_grid_lower_left_v2,
    initial_condition_gaussian_by_physical_length_dense_grid_lower_left,
    initial_condition_map_dense_to_coarse_grid_lower_left)
from CBM_FEM_Comparison.utils.load_parameter_3d import parse_arguments_3d, load_simulation_parameters_3d
from common_utils.diffusion_fit_function import calculate_coarse_from_finer, select_best_initial_guess, calculate_rmse
from common_utils.common_tool_function import save_3d_values_by_axes

class CellModelSolver3D:
    """3D Cell-Based Model Solver"""
    def __init__(self):
        self.vx = None
        self.vy = None
        self.vz = None
        self.current_grids_for_fdm = None
        self.cell_volume = None
        self.x_cell_ratio = None
        self.y_cell_ratio = None
        self.z_cell_ratio = None
        self.xy_edge_ratio = None
        self.xz_edge_ratio = None
        self.yz_edge_ratio = None
        self.corner_ratio = None

    def setup_initial_condition_3d(self, params):
        dense_grids_3d = initial_condition_gaussian_3d_by_physical_length_dense_grid_lower_left_v2(
            params['init_value_for_area'],
            params['dense_grid_size_xy'],
            params['dense_grid_size_z'],
            params['physical_length_xy'],
            params['physical_length_z'],
            params['center_initial_physical_length_xy'],
            params['center_initial_physical_length_z'],
            params['gaussian_sigma_xy'],
            params['gaussian_sigma_z'],
            params['gaussian_amplification_coefficient'])
        return np.array(dense_grids_3d)

    def setup_initial_condition_2d_for_lambda(self, params):
        dense_grids = initial_condition_gaussian_by_physical_length_dense_grid_lower_left(
            params['init_value_for_area'],
            params['dense_grid_size_for_fdm'],
            params['physical_length_xy'],
            params['center_initial_physical_length_xy'],
            params['gaussian_sigma_xy'],
            params['gaussian_amplification_coefficient'])
        current_date = datetime.now().strftime("%Y-%m-%d")
        save_path_initial_condition = params['base_path'] + 'solver_result/' + params[
            'model_name'] + '/initial_condition'
        save_path_with_date_initial_condition = os.path.join(save_path_initial_condition, current_date,
                                                             params['parameter_name'])
        save_path_initial_condition_fdm = params['base_path'] + 'solver_result/' + params[
            'model_name'] + '/initial_condition/fdm_diffusion'
        save_path_with_date_initial_condition_fdm = os.path.join(save_path_initial_condition_fdm, current_date,
                                                                 params['parameter_name'])
        current_grids_2d = np.array(initial_condition_map_dense_to_coarse_grid_lower_left(
            params['init_value_for_area'],
            dense_grids,
            params['coarse_grid_size_for_fdm'],
            params['physical_length_xy'],
            params['center_initial_physical_length_xy'],
            save_path_with_date_initial_condition,
            params['decimal_point'],
            'cell-model'))
        current_grids_2d_for_fdm = np.array(initial_condition_map_dense_to_coarse_grid_lower_left(
            params['init_value_for_area'],
            dense_grids,
            min(params['dense_grid_size_for_fdm'], params['coarse_grid_size_for_fdm'] * 2),
            params['physical_length_xy'],
            params['center_initial_physical_length_xy'],
            save_path_with_date_initial_condition_fdm,
            params['decimal_point'],
            'fdm-diffusion'))
        return current_grids_2d, current_grids_2d_for_fdm

    def fdm_model_diffusion(self, params, initial_grids_for_fdm, cur_lambda_f):
        r = cur_lambda_f
        dt = params['dt'] / 2
        h = params['cell_length_for_fdm'] / 2
        all_time_steps = params['all_running_time_step'] * 2
        current_grids_for_fdm = copy.deepcopy(initial_grids_for_fdm)
        r_dt_h2 = r * dt / (h * h)
        for t in range(all_time_steps):
            up = np.roll(current_grids_for_fdm, 1, axis=0)
            down = np.roll(current_grids_for_fdm, -1, axis=0)
            left = np.roll(current_grids_for_fdm, 1, axis=1)
            right = np.roll(current_grids_for_fdm, -1, axis=1)
            up[0, :] = down[-1, :] = left[:, 0] = right[:, -1] = params['init_value_for_area']
            diffusion_term_for_fdm = r_dt_h2 * (up + down + left + right - 4 * current_grids_for_fdm)
            next_grids_for_fdm = current_grids_for_fdm + diffusion_term_for_fdm
            current_grids_for_fdm = copy.deepcopy(next_grids_for_fdm)
        return current_grids_for_fdm

    def residuals(self, lambda_c, init_dicts, fdm_solution, initial_grids):
        _, cell_solution = self.cell_model_diffusion(lambda_c[0], init_dicts, initial_grids)
        return (cell_solution - fdm_solution).ravel()

    def optimize_lambda_c(self, init_dicts, initial_guess, fdm_solution_values, initial_grids):
        result = least_squares(
            self.residuals,
            [initial_guess],
            args=(init_dicts, fdm_solution_values, initial_grids),
            method='trf',
            bounds=(0, np.inf),
            ftol=1e-8,
            xtol=1e-8,
            gtol=1e-8,
            verbose=0)
        return result.x[0]

    def interation_area_diffusion(self, current_grids, xy_cell_area_diffusion_ratio, corner_cell_area_diffusion_ratio):
        up = np.roll(current_grids, 1, axis=0)
        down = np.roll(current_grids, -1, axis=0)
        left = np.roll(current_grids, 1, axis=1)
        right = np.roll(current_grids, -1, axis=1)
        up[0, :] = down[-1, :] = left[:, 0] = right[:, -1] = 0
        left_down = np.roll(left, -1, axis=0)
        left_up = np.roll(left, 1, axis=0)
        right_down = np.roll(right, -1, axis=0)
        right_up = np.roll(right, 1, axis=0)
        left_down[:, 0] = left_down[-1, :] = left_up[:, 0] = left_up[0, :] = 0
        right_down[:, -1] = right_down[-1, :] = right_up[:, -1] = right_up[0, :] = 0
        diffusion_term = (xy_cell_area_diffusion_ratio * (up + down + left + right - 4 * current_grids) +
                          corner_cell_area_diffusion_ratio * (
                                  left_down + left_up + right_down + right_up - 4 * current_grids))
        return current_grids + diffusion_term

    def cell_model_diffusion(self, lambda_c, params, initial_grids):
        r = lambda_c
        dt = params['dt']
        L = params['cell_length_for_fdm']
        all_time_steps = params['all_running_time_step']
        current_grids = copy.deepcopy(initial_grids)
        c1 = dt * r * L
        c2 = L
        xy_cell_area_diffusion = c1 * c2
        corner_cell_area_diffusion = c1 * c1
        cell_area_r = ((1 + dt * r) * L) ** 2
        xy_cell_area_diffusion_ratio = xy_cell_area_diffusion / cell_area_r
        corner_cell_area_diffusion_ratio = corner_cell_area_diffusion / cell_area_r
        for t in range(all_time_steps):
            next_grids = self.interation_area_diffusion(current_grids,
                                                        xy_cell_area_diffusion_ratio,
                                                        corner_cell_area_diffusion_ratio)
            current_grids = copy.deepcopy(next_grids)
        return r, current_grids

    def calculate_lambda_values_separately(self, params, initial_grids_for_fdm, initial_grids, cur_lambda_f):
        fdm_diffusion_solution_values = self.fdm_model_diffusion(params, initial_grids_for_fdm, cur_lambda_f)
        fdm_diffusion_solution_values_coarser = calculate_coarse_from_finer(fdm_diffusion_solution_values)
        root_method1 = select_best_initial_guess(
            params['dt'],
            params['cell_length_xy'],
            cur_lambda_f)
        method_root_values = [root_method1]
        method_names = ['Method1']
        methods_results = []
        for root_value, method_name in zip(method_root_values, method_names):
            _, cell_solution = self.cell_model_diffusion(root_value, params, initial_grids)
            rmse = calculate_rmse(cell_solution, fdm_diffusion_solution_values_coarser)
            methods_results.append({'name': method_name, 'root': root_value, 'rmse': rmse})
        best_initial_guess = root_method1
        optimal_lambda_c = self.optimize_lambda_c(
            params,
            best_initial_guess,
            fdm_diffusion_solution_values_coarser,
            initial_grids)
        _, optimized_solution = self.cell_model_diffusion(optimal_lambda_c, params, initial_grids)
        optimized_rmse = calculate_rmse(optimized_solution, fdm_diffusion_solution_values_coarser)
        methods_results.append({
            'name': 'Optimized',
            'root': optimal_lambda_c,
            'rmse': optimized_rmse})
        return methods_results

    def setup_flow_parameters(self, params, grid_shape):
        L_xy = params['cell_length_xy']
        L_z = params['cell_length_z']
        dt = params['dt']
        self.vx = params['vx']
        self.vy = params['vy']
        self.vz = params['vz']
        self.cell_volume = L_xy * L_xy * L_z
        a1 = abs(self.vx) * dt
        a2 = L_xy - a1
        b1 = abs(self.vy) * dt
        b2 = L_xy - b1
        c1_conv = abs(self.vz) * dt
        c2_conv = L_z - c1_conv
        self.x_cell_ratio = (a1 * b2 * c2_conv) / self.cell_volume
        self.y_cell_ratio = (a2 * b1 * c2_conv) / self.cell_volume
        self.z_cell_ratio = (a2 * b2 * c1_conv) / self.cell_volume
        self.xy_edge_ratio = (a1 * b1 * c2_conv) / self.cell_volume
        self.xz_edge_ratio = (a1 * b2 * c1_conv) / self.cell_volume
        self.yz_edge_ratio = (a2 * b1 * c1_conv) / self.cell_volume
        self.corner_ratio = (a1 * b1 * c1_conv) / self.cell_volume

    def solve(self, current_grids, params):
        total_calculation_time = 0
        for t in range(params['all_running_time_step']):
            iteration_start = time.time()
            next_grids = self._iteration_step_3d(current_grids, params)
            current_grids = copy.deepcopy(next_grids)
            iteration_end = time.time()
            total_calculation_time += iteration_end - iteration_start
        final_time_step = params['all_running_time_step']
        self.save_results(final_time_step, params, current_grids)
        return total_calculation_time

    def _iteration_step_3d(self, current_grids, params):
        up = np.roll(current_grids, 1, axis=0)
        down = np.roll(current_grids, -1, axis=0)
        left = np.roll(current_grids, 1, axis=1)
        right = np.roll(current_grids, -1, axis=1)
        front = np.roll(current_grids, -1, axis=2)
        back = np.roll(current_grids, 1, axis=2)
        up[0, :, :] = down[-1, :, :] = left[:, 0, :] = right[:, -1, :] = front[:, :, -1] = back[:, :, 0] = params['init_value_for_area']
        left_down = np.roll(left, -1, axis=0)
        left_up = np.roll(left, 1, axis=0)
        right_down = np.roll(right, -1, axis=0)
        right_up = np.roll(right, 1, axis=0)
        left_front = np.roll(left, 1, axis=2)
        left_back = np.roll(left, -1, axis=2)
        right_front = np.roll(right, 1, axis=2)
        right_back = np.roll(right, -1, axis=2)
        up_front = np.roll(up, 1, axis=2)
        up_back = np.roll(up, -1, axis=2)
        down_front = np.roll(down, 1, axis=2)
        down_back = np.roll(down, -1, axis=2)
        edge_grids = [left_down, left_up, right_down, right_up,
                      left_front, left_back, right_front, right_back,
                      up_front, up_back, down_front, down_back]
        for edge_grid in edge_grids:
            edge_grid[0, :, :] = edge_grid[-1, :, :] = params['init_value_for_area']
            edge_grid[:, 0, :] = edge_grid[:, -1, :] = params['init_value_for_area']
            edge_grid[:, :, 0] = edge_grid[:, :, -1] = params['init_value_for_area']
        convection_term = self._calculate_convection_term_3d(current_grids, up, down, left, right, front, back,
                                                             left_down, left_back, down_back, left_up, left_front,
                                                             down_front, up_back)
        return current_grids + convection_term

    def _calculate_convection_term_3d(self, current_grids, up, down, left, right, front, back,
                                      left_down, left_back, down_back, left_up, left_front, down_front, up_back):
        if self.vx >= 0 and self.vy >= 0 and self.vz >= 0:
            convection_term = (
                    self.x_cell_ratio * (back - current_grids) +
                    self.y_cell_ratio * (left - current_grids) +
                    self.z_cell_ratio * (up - current_grids) +
                    self.xy_edge_ratio * (left_back - current_grids) +
                    self.xz_edge_ratio * (up_back - current_grids) +
                    self.yz_edge_ratio * (left_up - current_grids) +
                    self.corner_ratio * (np.roll(left_up, -1, axis=2) - current_grids)  # left_up_front
            )
        else:
            convection_term = (
                    self.x_cell_ratio * (back - current_grids) +
                    self.y_cell_ratio * (left - current_grids) +
                    self.z_cell_ratio * (up - current_grids) +
                    self.xy_edge_ratio * (left_back - current_grids) +
                    self.xz_edge_ratio * (down_back - current_grids) +
                    self.yz_edge_ratio * (left_up - current_grids) +
                    self.corner_ratio * (np.roll(left_up, -1, axis=2) - current_grids)
            )
        return convection_term

    def save_results(self, time_step, params, current_grids):
        save_3d_values_by_axes(time_step, params, current_grids, params.get('decimal_point'))

def main():
    args = parse_arguments_3d(solver_type='cbm_3d')
    params = load_simulation_parameters_3d(args, solver_type='cbm_3d')
    solver = CellModelSolver3D()
    print(f"\nStart the 3D solution process")
    initial_grids_3d = solver.setup_initial_condition_3d(params)
    initial_grids_2d, initial_grids_2d_for_fdm = solver.setup_initial_condition_2d_for_lambda(params)
    lambda_xy_0_list = solver.calculate_lambda_values_separately(params, initial_grids_2d_for_fdm, initial_grids_2d, params['lambda_xy_0'])
    lambda_z_0_list = solver.calculate_lambda_values_separately(params, initial_grids_2d_for_fdm, initial_grids_2d, params['lambda_z_0'])
    lambda_c_xy_0 = lambda_xy_0_list[1]['root']
    lambda_c_z_0 = lambda_z_0_list[1]['root']
    params['lambda_xy_0'] = lambda_c_xy_0
    params['lambda_z_0'] = lambda_c_z_0
    current_grids = copy.deepcopy(initial_grids_3d)
    solver.setup_flow_parameters(params, current_grids.shape)
    solve_time = solver.solve(current_grids, params)
    print(f"3D solving completed, time consuming: {solve_time:.2f} s")
    print("\n3D Simulation completed")

if __name__ == "__main__":
    main()