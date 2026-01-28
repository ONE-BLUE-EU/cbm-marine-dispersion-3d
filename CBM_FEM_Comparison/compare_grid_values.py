import sys
import numpy as np
import re

def parse_solver_file(filename, solver_type=None):
    with open(filename, 'r', encoding='utf-8') as file:
        content = file.read()
    dim_match = re.search(r'Dimensions:\s*(\d+)\s*x\s*(\d+)\s*x\s*(\d+)', content)
    if dim_match:
        orig_dim_x, orig_dim_y, orig_dim_z = map(int, dim_match.groups())
    else:
        sys.exit(0)
    if solver_type == 'fem':
        dim_x = orig_dim_x - 2
        dim_y = orig_dim_y - 2
        dim_z = orig_dim_z - 2
    else:
        dim_x = orig_dim_x
        dim_y = orig_dim_y
        dim_z = orig_dim_z
    data = np.zeros((dim_z, dim_x, dim_y))
    layers = re.split(r'=== Z-Layer \d+ ===', content)
    if solver_type == 'fem':
        start_layer = 1
        end_layer = min(len(layers) - 1, orig_dim_z + 1) - 1
    else:
        start_layer = 0
        end_layer = min(len(layers) - 1, orig_dim_z + 1)
    layer_count = 0
    for i in range(start_layer + 1, end_layer + 1):
        if i >= len(layers) or layer_count >= dim_z:
            break
        layer_text = layers[i]
        numbers = re.findall(r'[\d.-]+', layer_text)
        numbers = [float(num) for num in numbers]
        if len(numbers) >= orig_dim_x * orig_dim_y:
            layer_data = np.array(numbers[:orig_dim_x * orig_dim_y]).reshape(orig_dim_x, orig_dim_y)
            if solver_type == 'fem':
                inner_data = layer_data[1:-1, 1:-1]
                data[layer_count] = inner_data
            else:
                data[layer_count] = layer_data
            layer_count += 1
    return data, solver_type

def calculate_rmse(data1, data2):
    if data1.shape != data2.shape:
        raise ValueError(f"data shape not match: {data1.shape} vs {data2.shape}")
    mse = np.mean((data1 - data2) ** 2)
    rmse = np.sqrt(mse)
    return rmse

def calculate_relative_rmse(data1, data2):
    if data1.shape != data2.shape:
        raise ValueError(f"data shape not match: {data1.shape} vs {data2.shape}")
    epsilon = 1e-10
    element_wise_relative_error = (data2 - data1) ** 2 / (data1 ** 2 + epsilon)
    relative_error = np.sqrt(np.mean(element_wise_relative_error))
    return relative_error

def analyze_differences(data1, data2):
    diff = np.abs(data1 - data2)
    stats = {'rmse': calculate_rmse(data1, data2),
        'relative_rmse': calculate_relative_rmse(data1, data2)}
    return stats, diff

def main():
    abs_path = ''
    file1_path = '.txt'
    file2_path = '.txt'
    solver1_type = 'fem'
    solver2_type = 'cbm'
    data1, type1 = parse_solver_file(abs_path + file1_path, solver1_type)
    data2, type2 = parse_solver_file(abs_path+ file2_path, solver2_type)
    if data1.shape != data2.shape:
        print(f"\nerror: data shape not match!")
        return
    stats, diff_array = analyze_differences(data1, data2)
    print(f"\nsolution compare ({type1} vs {type2})")
    print(f"RMSE: {stats['rmse']:.8f}")
    print(f"Relative RMSE: {stats['relative_rmse']:.8f}")

if __name__ == "__main__":
    main()