# -*- coding: utf-8 -*-
# @Time    : 20-01-2026 11:32
# @Author  : snow
# @FileName: cbm_solver_reaction.py
# @Software: PyCharm

import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '..'))
import numpy as np
import time
import copy
from Chemical_Reaction_Validation.utils.load_parameter_3d_reaction import (parse_arguments_3d_reaction,load_simulation_parameters_3d_reaction)
from common_utils.common_tool_function import save_3d_values_by_axes

class CellModelReactionSolver3D:
    """3D Cell-Based Model Solver - REACTION mode validation"""
    def __init__(self):
        self.k_reaction_3d = None

    def calculate_depth_dependent_reaction_coefficients(self, params, grid_shape):
        Nz, Ny, Nx = grid_shape
        L = params['cell_length_z']
        k_photo_surface_h = params['k_photo_surface']
        k_photo_surface = k_photo_surface_h / 3600.0
        H_light = params['H_light']
        z_physical = np.arange(Nz) * L
        k_photo_z = k_photo_surface * np.exp(-z_physical / H_light)
        self.k_reaction_3d = np.broadcast_to(k_photo_z[:, np.newaxis, np.newaxis],(Nz, Ny, Nx))

    def setup_initial_condition_3d(self, params):
        initial_condition_type = params.get('initial_condition_type', 'gaussian')
        if initial_condition_type == 'uniform':
            dense_grids_3d = np.full(
                (params['dense_grid_size_z'], params['dense_grid_size_xy'], params['dense_grid_size_xy']),
                params['init_value_for_area'],
                dtype=np.float64)
        else:
            sys.exit("Unknown initial condition type")
        return np.array(dense_grids_3d)

    def setup_flow_parameters(self, params, grid_shape):
        self.calculate_depth_dependent_reaction_coefficients(params, grid_shape)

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
        reaction_term = self.k_reaction_3d * params['dt'] * current_grids
        return current_grids - reaction_term

    def save_results(self, time_step, params, current_grids):
        save_3d_values_by_axes(time_step, params, current_grids, params.get('decimal_point'))

def main():
    args = parse_arguments_3d_reaction(solver_type='cbm_3d')
    params = load_simulation_parameters_3d_reaction(args, solver_type='cbm_3d')
    solver = CellModelReactionSolver3D()
    initial_grids_3d = solver.setup_initial_condition_3d(params)
    current_grids = copy.deepcopy(initial_grids_3d)
    solver.setup_flow_parameters(params, current_grids.shape)
    solve_time = solver.solve(current_grids, params)
    print("\n3D Simulation completed")

if __name__ == "__main__":
    main()