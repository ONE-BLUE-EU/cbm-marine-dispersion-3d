# -*- coding: utf-8 -*-
# @Author  : snow
# @FileName: load_parameter_3d.py
# @Software: PyCharm

import yaml
import argparse
import os

def parse_arguments_3d(solver_type=None):
    """Parse command line arguments for 3D Cell Model"""
    parser = argparse.ArgumentParser(description='3D Cell Model Solver for Convection-Diffusion Equation')
    parser.add_argument('--base_path', type=str, default='/home/username/PycharmProjects/cbm-marine-dispersion-3d/CBM_FEM_Comparison')
    parser.add_argument('--config_path', type=str, default='configs/common_parameter_config_3d.yaml',help='Path to configuration file')
    parser.add_argument('--vx', type=float, default=1, help='X-direction velocity component')
    parser.add_argument('--vy', type=float, default=1, help='Y-direction velocity component')
    parser.add_argument('--vz', type=float, default=0.5, help='Z-direction velocity component')
    parser.add_argument('--r', type=float, default=1.12e-3, help='Diffusion coefficient')
    parser.add_argument('--dense_grid_size_xy', type=int, default=40, help='3D dense grid size (xy dimension)')
    parser.add_argument('--dense_grid_size_z', type=int, default=20)
    parser.add_argument('--coarse_grid_size_xy', type=int, default=10, help='3D coarse grid size (xy dimension)'),
    parser.add_argument('--coarse_grid_size_z', type=int, default=5)
    parser.add_argument('--dense_grid_size_for_fdm', type=int, default=200, help='2D dense grid size')
    parser.add_argument('--coarse_grid_size_for_fdm', type=int, default=100, help='2D coarse grid size'),
    parser.add_argument('--dt', type=float, default=1, help='Time step size')
    parser.add_argument('--all_running_time_step', type=int, default=60, help='Total number of time steps')
    parser.add_argument('--save_per_real_time_by_seconds', type=int, default=10, help='Save interval in seconds')
    if solver_type == 'fem_3d':
        parser.add_argument('--comsol_model_path', type=str, default='comsol_model/3D_convection_vx1.mph',
                            help='Path to the COMSOL 3D model file (.mph)')
    parser.add_argument('--lambda_xy_0', type=float, default=10, help='Surface horizontal diffusion coefficient (m²/s)')
    parser.add_argument('--lambda_z_0', type=float, default=1.12e-5, help='Surface vertical diffusion coefficient (m²/s)')
    parser.add_argument('--H_xy', type=float, default=10.0, help='Horizontal diffusion decay scale (m)')
    parser.add_argument('--H_z', type=float, default=5.0, help='Vertical diffusion decay scale (m)')
    parser.add_argument('--k_photo_surface', type=float, default=0.01, help='reaction rate')
    parser.add_argument('--model_name', type=str, default=str(solver_type), help='Model name for output directory')
    parser.add_argument('--output_base', type=str, default='solver_result', help='Base output directory')
    return parser.parse_args()

def load_simulation_parameters_3d(args, solver_type=None):
    parameter_path = os.path.join(args.base_path, args.config_path)
    if not os.path.exists(parameter_path):
        raise FileNotFoundError(f"Configuration file does not exist: {parameter_path}")
    with open(parameter_path, 'r') as file:
        config = yaml.load(file, Loader=yaml.FullLoader)
    parameters = {
        'dense_grid_size_xy': args.dense_grid_size_xy,
        'coarse_grid_size_xy': args.coarse_grid_size_xy,
        'dense_grid_size_z': args.dense_grid_size_z,
        'coarse_grid_size_z': args.coarse_grid_size_z,
        'dense_grid_size_for_fdm': args.dense_grid_size_for_fdm,
        'coarse_grid_size_for_fdm': args.coarse_grid_size_for_fdm,
        'vx': args.vx,
        'vy': args.vy,
        'vz': args.vz,
        'r': args.r,
        'dt': args.dt,
        'all_running_time_step': args.all_running_time_step,
        'save_per_real_time_by_seconds': args.save_per_real_time_by_seconds,
        'model_name': args.model_name,
        'base_path': args.base_path,
        'physical_length_xy': config['initial_conditions']['physical_length_xy'],
        'center_initial_physical_length_xy': config['initial_conditions']['center_initial_physical_length_xy'],
        'physical_length_z': config['initial_conditions']['physical_length_z'],
        'center_initial_physical_length_z': config['initial_conditions']['center_initial_physical_length_z'],
        'decimal_point': config['output_flag']['decimal_point'],
        'gaussian_sigma_xy': config['initial_conditions']['gaussian_sigma_xy'],
        'gaussian_sigma_z': config['initial_conditions']['gaussian_sigma_z'],
        'gaussian_amplification_coefficient': config['initial_conditions']['gaussian_amplification_coefficient'],
        'init_value_for_area': config['initial_conditions']['init_value_for_area'],
        'lambda_xy_0': config['dynamic_lambda']['lambda_xy_0'],
        'lambda_z_0': config['dynamic_lambda']['lambda_z_0'],
        'H_xy': config['dynamic_lambda']['H_xy'],
        'H_z': config['dynamic_lambda']['H_z']}
    parameters['gaussian_sigma'] = parameters['gaussian_sigma_xy']
    parameters['center_initial_physical_length_x'] = parameters['center_initial_physical_length_xy']
    parameters['center_initial_physical_length_y'] = parameters['center_initial_physical_length_xy']
    parameters['center_initial_physical_length_z'] = parameters['center_initial_physical_length_z']
    cell_length_xy = parameters['physical_length_xy'] / parameters['dense_grid_size_xy']
    cell_length_z = parameters['physical_length_z'] / parameters['dense_grid_size_z']
    parameters['cell_length_xy'] = cell_length_xy
    parameters['cell_length_z'] = cell_length_z
    if solver_type == 'cbm_3d':
        parameters['cell_length_for_fdm'] = parameters['physical_length_xy'] / parameters['coarse_grid_size_for_fdm']
    if solver_type == 'fem_3d':
        boundary_type = config['FEM_boundary_type']
        parameters['FEM_boundary_type'] = boundary_type
        if boundary_type == 'fixed':
            computational_physical_length_x = parameters['physical_length_xy']
            computational_physical_length_y = parameters['physical_length_xy']
            computational_physical_length_z = parameters['physical_length_z']
            computational_dense_grid_size_xy = parameters['dense_grid_size_xy']
            computational_dense_grid_size_z = parameters['dense_grid_size_z']
        elif boundary_type == 'virtual':
            computational_physical_length_x = parameters['physical_length_xy'] + 2 * cell_length_xy
            computational_physical_length_y = parameters['physical_length_xy'] + 2 * cell_length_xy
            computational_physical_length_z = parameters['physical_length_z'] + 2 * cell_length_z
            computational_dense_grid_size_xy = parameters['dense_grid_size_xy'] + 2
            computational_dense_grid_size_z = parameters['dense_grid_size_z'] + 2
        else:
            raise ValueError(f"Unsupported boundary type: {boundary_type}")
        parameters['computational_physical_length_x'] = computational_physical_length_x
        parameters['computational_physical_length_y'] = computational_physical_length_y
        parameters['computational_physical_length_z'] = computational_physical_length_z
        parameters['computational_dense_grid_size_xy'] = computational_dense_grid_size_xy
        parameters['computational_dense_grid_size_z'] = computational_dense_grid_size_z
        comsol_model_path = os.path.join(args.base_path, getattr(args, 'comsol_model_path'))
        parameters['comsol_model_path'] = comsol_model_path
    parameter_name = (
        f"3d_r{parameters['r']}_dx{cell_length_xy}_dt{parameters['dt']}")
    parameters['parameter_name'] = parameter_name
    parameters['enable_decimal_format'] = True
    parameters['decimal_point'] = 6
    return parameters