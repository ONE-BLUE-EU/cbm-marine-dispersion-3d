# -*- coding: utf-8 -*-
# @Time    : 15-09-2025 15:13
# @Author  : snow
# @FileName: comsol_solver_3d_reaction.py
# @Software: PyCharm

import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '..'))
import mph
import numpy as np
from datetime import datetime
import time
from Chemical_Reaction_Validation.utils.load_parameter_3d_reaction import parse_arguments_3d_reaction, load_simulation_parameters_3d_reaction
from common_utils.common_tool_function import save_3d_values_by_axes

class Comsol3DReactionSolver:
    """3D FEM Solver with photodegradation reaction term"""
    def __init__(self, model_path):
        self.client = mph.start()
        self.model = self.client.load(model_path)

    def matrix_to_fem_coordinates_3d(self, matrix_x, matrix_y, matrix_z, rows, cols, heights, physical_length_x,
                                     physical_length_y, physical_length_z):
        cell_size_x = physical_length_x / (cols - 1)
        cell_size_y = physical_length_y / (rows - 1)
        cell_size_z = physical_length_z / (heights - 1)
        fem_x = matrix_y * cell_size_x
        fem_y = (rows - 1 - matrix_x) * cell_size_y
        fem_z = matrix_z * cell_size_z
        return fem_x, fem_y, fem_z

    def create_initial_condition_3d_uniform(self, params):
        init_value = params['init_value_for_area']
        nz = params['dense_grid_size_z']
        nx = params['dense_grid_size_xy']
        ny = params['dense_grid_size_xy']
        cell_size_xy = params['physical_length_xy'] / (nx - 0)
        cell_size_z = params['physical_length_z'] / (nz - 1)
        fem_data = []
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    fem_x = j * cell_size_xy
                    fem_y = i * cell_size_xy
                    fem_z = k * cell_size_z
                    value = init_value
                    fem_data.append([fem_x, fem_y, fem_z, value])
        current_date = datetime.now().strftime("%Y-%m-%d")
        save_path_init_con_cor_trans = params['base_path'] + '/solver_result/' + params[
            'model_name'] + '/initial_condition_cor_transfer'
        save_path_with_data_init_con_cor_trans = os.path.join(save_path_init_con_cor_trans, current_date, params['parameter_name'])
        if not os.path.exists(save_path_with_data_init_con_cor_trans):
            os.makedirs(save_path_with_data_init_con_cor_trans)
        filename = os.path.join(save_path_with_data_init_con_cor_trans,'initial_condition_3d_uniform.txt')
        np.savetxt(filename, fem_data,
                   delimiter='\t',
                   header='x\ty\tz\tvalue',
                   comments='')
        return filename

    def get_geometry_info_3d(self, java_model, debug_flag):
        geom = java_model.component('comp1').geom('geom1')
        block_features = [tag for tag in geom.feature().tags() if str(tag).startswith('blk')]
        if block_features:
            block = geom.feature(block_features[0])
            size = block.getDoubleArray('size')
            pos = block.getDoubleArray('pos')
            base = block.getString('base')
            width, height, depth = size[0], size[1], size[2]
            pos_x, pos_y, pos_z = pos[0], pos[1], pos[2]
            return {'width': float(width), 'height': float(height), 'depth': float(depth), 'base': base, 'position': (float(pos_x), float(pos_y), float(pos_z))}
        else:
            print("Block geometry not found")
            return None

    def setup_geometry_3d(self, java_model, width=1000.0, height=1000.0, depth=500.0, position=(0, 0, 0), base='corner', debug_flag=False):
        geom = java_model.component('comp1').geom('geom1')
        block_features = [tag for tag in geom.feature().tags() if str(tag).startswith('blk')]
        if block_features:
            block = geom.feature(block_features[0])
            block.set('size', [str(width), str(height), str(depth)])
            block.set('pos', [str(position[0]), str(position[1]), str(position[2])])
            block.set('base', base)
        else:
            block = geom.create('blk1', 'Block')
            block.set('size', [str(width), str(height), str(depth)])
            block.set('pos', [str(position[0]), str(position[1]), str(position[2])])
            block.set('base', base)
        geom.run()
        geometry_info = {
            'width': float(width),
            'height': float(height),
            'depth': float(depth),
            'base': base,
            'position': position}
        return geometry_info

    def setup_structured_mesh_3d(self, java_model, nx, ny, nz, debug_flag=False):
        mesh = java_model.mesh('mesh1')
        mapped_feature = mesh.feature('map1')
        swept_feature = mesh.feature('swe1')
        if 'dis1' in mapped_feature.feature().tags():
            dis_x = mapped_feature.feature('dis1')
        else:
            dis_x = mapped_feature.create('dis1', 'Distribution')
        dis_x.set('numelem', str(nx))
        if 'dis2' in mapped_feature.feature().tags():
            dis_y = mapped_feature.feature('dis2')
        else:
            dis_y = mapped_feature.create('dis2', 'Distribution')
        dis_y.set('numelem', str(ny))
        if 'dis1' in swept_feature.feature().tags():
            dis_z = swept_feature.feature('dis1')
        else:
            dis_z = swept_feature.create('dis1', 'Distribution')
        dis_z.set('numelem', str(nz))
        mesh.run()
        return True

    def setup_reaction_term(self, java_model, params, debug_flag=False):
        """
        a = k_photo_surface * exp(-z/H_light)
        """
        physics = java_model.physics('scdeq')
        k_photo_surface = params['k_photo_surface'] / 3600
        H_light = params['H_light']
        param = java_model.param()
        param.set('k_photo_surface', str(k_photo_surface), '(1/s)')
        param.set('H_light', str(H_light) + '[m]', '(m)')
        cdeq_features = [tag for tag in physics.feature().tags() if 'cdeq' in str(tag).lower()]
        if cdeq_features:
            cdeq = physics.feature(cdeq_features[0])
            absorption_expr = f'{k_photo_surface}*exp(-z/{H_light})'
            cdeq.set('a', absorption_expr)
            cdeq.set('c', '0')
            cdeq.set('be', ['0', '0', '0'])
            print(f"Reaction term setup completed:")
            print(f"  Absorption coefficient a = {absorption_expr}")
            print(f"  k_photo_surface = {k_photo_surface} s⁻¹")
            print(f"  H_light = {H_light} m")
        else:
            print("Warning: Could not find cdeq feature, attempting alternative setup...")
            physics.feature('scdeq1').set('a', f'{k_photo_surface}*exp(-z/{H_light})')
            physics.feature('scdeq1').set('c', '0')
            physics.feature('scdeq1').set('be', ['0', '0', '0'])

    def setup_model_3d(self, initial_condition_file, params, debug_flag):
        java_model = self.model.java
        physics = java_model.physics('scdeq')
        self.setup_geometry_3d(
            java_model,
            width=params['physical_length_xy'],
            height=params['physical_length_xy'],
            depth=params['physical_length_z'],
            position=(0, 0, 0),
            base='corner',
            debug_flag=debug_flag)
        self.setup_mesh_3d(java_model,
                           params['dense_grid_size_xy'],
                           params['dense_grid_size_xy'],
                           params['dense_grid_size_z'] - 1)
        self.setup_initial_condition_3d(java_model, physics, initial_condition_file, debug_flag)
        self.setup_reaction_term(java_model, params, debug_flag)

    def setup_mesh_3d(self, java_model, grid_size_x, grid_size_y, grid_size_z):
        self.setup_structured_mesh_3d(
            java_model,
            nx=grid_size_x,
            ny=grid_size_y,
            nz=grid_size_z,
            debug_flag=True)

    def setup_initial_condition_3d(self, java_model, physics, initial_condition_file, debug_flag):
        if initial_condition_file:
            function_group = java_model.func()
            function_group.create('int1', 'Interpolation')
            int_func = function_group.get('int1')
            int_func.set('source', 'file')
            int_func.set('filename', initial_condition_file)
            int_func.set('interp', 'neighbor')
            physics.feature('init1').set('initialValue', 'int1(x,y,z)')
        else:
            print(f"set initial condition parameters error")
            sys.exit()

    def setup_time_solver_3d(self, java_model, dt=0.01, all_running_time_step=10, save_per_real_time_by_seconds=600):
        time_solver = java_model.sol('sol1').feature('t1')
        time_solver.set('odesolvertype', 'implicit')
        time_solver.set('timemethod', 'bdf')
        time_solver.set('tstepsbdf', 'strict')
        time_solver.set('initialstepbdf', str(dt))
        time_solver.set('initialstepbdfactive', 'on')
        time_solver.set('maxstepconstraintbdf', 'const')
        time_solver.set('maxstepbdf', str(dt))
        time_solver.set('maxorder', '2')
        time_solver.set('minorder', '1')
        time_solver.set('bdforder', '2')
        time_solver.set('eventtol', '0.01')
        time_solver.set('rtol', '0.005')
        time_solver.set('masssingular', 'maybe')
        time_solver.set('consistent', 'off')
        time_solver.set('estrat', 'include')
        total_time = dt * all_running_time_step
        save_interval = save_per_real_time_by_seconds
        time_solver.set('tunit', 's')
        time_solver.set('tlist', f'range(0,{save_interval},{total_time})')
        return True

    def solve_3d(self, dt=0.01, all_running_time_step=10, save_per_real_time_by_seconds=600):
        java_model = self.model.java
        self.setup_time_solver_3d(java_model, dt, all_running_time_step, save_per_real_time_by_seconds)
        print("\nStart solving 3D model")
        start_time = time.time()
        study = java_model.study('std1')
        study.run()
        end_time = time.time()
        solve_time = end_time - start_time
        print("3D Solving completed")
        return solve_time

    def export_results_3d(self, params, debug_flag):
        java_model = self.model.java
        current_date = datetime.now().strftime("%Y-%m-%d")
        save_path_comsol_original_result = params['base_path'] + '/solver_result/' + params['model_name'] + '/comsol_3d_original_result'
        save_path_with_date_comsol_ori_res = os.path.join(save_path_comsol_original_result, current_date, params['parameter_name'])
        if not os.path.exists(save_path_with_date_comsol_ori_res):
            os.makedirs(save_path_with_date_comsol_ori_res)
        comsol_original_result_filename = os.path.join(save_path_with_date_comsol_ori_res, 'comsol_3d_original_result.txt')
        dataset_tag = self._setup_dataset(java_model)
        self._setup_and_run_export_3d(java_model, dataset_tag, comsol_original_result_filename)
        result_grids = self.fem_to_matrix_coordinates_3d(comsol_original_result_filename, params, debug_flag)
        if not debug_flag:
            if os.path.exists(comsol_original_result_filename):
                os.remove(comsol_original_result_filename)
            for path in [save_path_with_date_comsol_ori_res, os.path.dirname(save_path_with_date_comsol_ori_res), save_path_comsol_original_result]:
                if os.path.isdir(path) and not os.listdir(path):
                    os.rmdir(path)
        return result_grids

    def _setup_dataset(self, java_model):
        datasets = java_model.result().dataset()
        dataset_tag = 'dset1'
        if dataset_tag in [str(tag) for tag in datasets.tags()]:
            datasets.remove(dataset_tag)
        dataset = datasets.create(dataset_tag, 'Solution')
        dataset.set('solution', 'sol1')
        return dataset_tag

    def _setup_and_run_export_3d(self, java_model, dataset_tag, filepath):
        export = java_model.result().export()
        export_tag = 'data1'
        if export_tag in [str(tag) for tag in export.tags()]:
            export.remove(export_tag)
        data_export = export.create(export_tag, 'Data')
        data_export.set('data', dataset_tag)
        data_export.set('filename', filepath)
        data_export.set('header', 'on')
        data_export.set('sort', 'on')
        data_export.set('expr', ['u'])
        data_export.set('innerinput', 'all')
        data_export.run()

    def fem_to_matrix_coordinates_3d(self, fem_results_file, params, debug_flag=False):
        data = np.loadtxt(fem_results_file, skiprows=9)
        x_coords = data[:, 0]
        y_coords = data[:, 1]
        z_coords = data[:, 2]
        values = data[:, 3:]
        time_steps = values.shape[1]
        nx = params['dense_grid_size_xy']
        ny = params['dense_grid_size_xy']
        nz = params['dense_grid_size_z']
        result_grids = np.full((time_steps, nz, nx, ny), params['init_value_for_area'], dtype=float)
        cell_size_x = params['physical_length_xy'] / (nx - 0)
        cell_size_y = params['physical_length_xy'] / (ny - 0)
        cell_size_z = params['physical_length_z'] / (nz - 1)
        for i in range(len(x_coords)):
            j_idx = int(round(x_coords[i] / cell_size_x))
            i_idx = int(round(y_coords[i] / cell_size_y))
            k_idx = int(round(z_coords[i] / cell_size_z))
            if 0 <= k_idx < nz and 0 <= i_idx < nx and 0 <= j_idx < ny:
                for t in range(time_steps):
                    result_grids[t, k_idx, j_idx, i_idx] = values[i, t]
        return result_grids

    def save_solution_to_file_3d(self, result_grids, params, print_to_console=True):
        time_steps = result_grids.shape[0]
        last_idx = time_steps - 1
        last_physical_time = last_idx * params['save_per_real_time_by_seconds']
        save_3d_values_by_axes(last_physical_time, params, result_grids[last_idx], params['decimal_point'])

def main():
    args = parse_arguments_3d_reaction(solver_type='fem_3d')
    params = load_simulation_parameters_3d_reaction(args, solver_type='fem_3d')
    solver = Comsol3DReactionSolver(params['comsol_model_path'])
    initial_file = solver.create_initial_condition_3d_uniform(params)
    solver.setup_model_3d(initial_file, params, False)
    solve_time = solver.solve_3d(
        dt=params['dt'],
        all_running_time_step=params['all_running_time_step'],
        save_per_real_time_by_seconds=params['save_per_real_time_by_seconds'])
    result_grids = solver.export_results_3d(params, False)
    solver.save_solution_to_file_3d(result_grids, params, print_to_console=False)
    print("\n3D Reaction  FEM Simulation Completed")

if __name__ == "__main__":
    main()