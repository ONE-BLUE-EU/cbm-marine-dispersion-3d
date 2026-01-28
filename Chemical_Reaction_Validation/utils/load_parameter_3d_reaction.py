# -*- coding: utf-8 -*-
# @Time    : 11-08-2025 14:47
# @Author  : snow
# @FileName: load_parameter_3d.py
# @Software: PyCharm
import yaml
import argparse
import os

def parse_arguments_3d_reaction(solver_type=None):
    parser = argparse.ArgumentParser(description='3D Cell Model Solver for Reaction')
    parser.add_argument('--base_path', type=str, default='/home/username/PycharmProjects/cbm-marine-dispersion-3d/Chemical_Reaction_Validation')
    parser.add_argument('--config_path', type=str,
                        default='configs/common_parameter_config_3d_reaction.yaml',
                        help='Path to configuration file')
    parser.add_argument('--dense_grid_size_xy', type=int, default=1,
                        help='3D dense grid size (xy dimension)')
    parser.add_argument('--dense_grid_size_z', type=int, default=100)
    parser.add_argument('--coarse_grid_size_xy', type=int, default=10,
                        help='3D coarse grid size (xy dimension)'),
    parser.add_argument('--coarse_grid_size_z', type=int, default=5)
    parser.add_argument('--dt', type=float, default=1,
                        help='Time step size')
    parser.add_argument('--all_running_time_step', type=int, default=200,
                        help='Total number of time steps')
    parser.add_argument('--save_per_real_time_by_seconds', type=int, default=10,
                        help='Save interval in seconds')
    if solver_type == 'fem_3d':
        parser.add_argument('--comsol_model_path', type=str,
                            default='comsol_model/3D_reaction.mph',
                            help='Path to the COMSOL 3D model file (.mph)')
    parser.add_argument('--model_name', type=str, default=str(solver_type),
                        help='Model name for output directory')
    parser.add_argument('--output_base', type=str, default='solver_result',
                        help='Base output directory')

    return parser.parse_args()


def load_simulation_parameters_3d_reaction(args, solver_type=None):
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
        'dt': args.dt,
        'all_running_time_step': args.all_running_time_step,
        'save_per_real_time_by_seconds': args.save_per_real_time_by_seconds,
        'model_name': args.model_name,
        'base_path': args.base_path,
        'initial_condition_type': config['initial_conditions']['initial_condition'],
        'physical_length_xy': config['initial_conditions']['physical_length_xy'],
        'physical_length_z': config['initial_conditions']['physical_length_z'],
        'decimal_point': config['output_flag']['decimal_point'],
        'init_value_for_area': config['initial_conditions']['init_value_for_area'],
        'k_chem': config['reaction']['k_chem'],
        'k_photo_surface': config['reaction']['k_photo_surface'],
        'H_light': config['reaction']['H_light']}
    if solver_type == 'fem_3d':
        comsol_model_path = os.path.join(args.base_path, getattr(args, 'comsol_model_path'))
        parameters['comsol_model_path'] = comsol_model_path
    cell_length_xy = parameters['physical_length_xy'] / parameters['dense_grid_size_xy']
    cell_length_z = parameters['physical_length_z'] / parameters['dense_grid_size_z']
    parameters['cell_length_xy'] = cell_length_xy
    parameters['cell_length_z'] = cell_length_z
    parameters['parameter_name'] = 'reaction'
    parameters['enable_decimal_format'] = True
    parameters['decimal_point'] = 6
    return parameters