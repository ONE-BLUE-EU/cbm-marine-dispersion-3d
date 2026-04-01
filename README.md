# A generalized cell-based model framework for contaminant dispersion in marine environments
This project contains the implementation for the paper:
**[A generalized cell-based model framework for contaminant dispersion in marine environments](https://doi.org/10.1016/j.eti.2026.104920)**.
It provides the source code for the proposed CBM model, 
along with the validation scripts used in this study (including the chemical reaction module and the FEM benchmark).

## Citation

If you find this repository useful for your research, please consider citing our above paper.

## cbm-marine-dispersion-3d

3D marine pollutant dispersion and reaction simulation framework, including:

- **CBM (Cell-Based Model)**: custom 3D solver on structured grids.
- **FEM (COMSOL)**: 3D finite element reference solver via `mph`.
- **Validation tools**: CBM and FEM comparison

The project currently has two main submodules:
- `CBM_FEM_Comparison/` 
- `Chemical_Reaction_Validation/`
---

## 1. Environment

### 1.1 Requirements

- **Python**: 3.9+
- **Python packages** (core):
  - `numpy`
  - `scipy`
  - `pyyaml`
  - `matplotlib` (for FEM plotting, optional)
  - `mph` (COMSOL LiveLink for Python)

Example installation:

```bash
pip install numpy scipy pyyaml matplotlib
# mph must be installed according to the official COMSOL documentation.
```

### 1.2 COMSOL & mph

FEM solvers require:

- COMSOL Multiphysics with LiveLink for Python.
- A working Python interface where `import mph` succeeds.
- Valid COMSOL model files:
  - `CBM_FEM_Comparison/comsol_model/3D_convection_vx1.mph`
  - `Chemical_Reaction_Validation/comsol_model/3D_reaction.mph`


## 2. Paths

Parameter loader:

```python
# CBM_FEM_Comparison/utils/load_parameter_3d.py
def parse_arguments_3d(solver_type=None):
    parser.add_argument('--base_path', type=str,
                        default='/home/username/PycharmProjects/cbm-marine-dispersion-3d/CBM_FEM_Comparison')
```

Parameter loader:

```python
# Chemical_Reaction_Validation/utils/load_parameter_3d_reaction.py
parser.add_argument('--base_path', type=str,
                    default='/home/username/PycharmProjects/cbm-marine-dispersion-3d/Chemical_Reaction_Validation')
```


## 3. How to Run

All commands assume you are in the repository root and have adjusted `base_path` defaults or pass them explicitly.

```bash
cd CBM_FEM_Comparison
python cbm_solver_3d.py \
  --base_path /path/to/CBM_FEM_Comparison \
  --config_path configs/common_parameter_config_3d.yaml
```


## 4. Output

All 3D grid outputs use `save_3d_values_by_axes` (in `common_utils/common_tool_function.py`):

- **Directory layout**

```text
<base_path>/solver_result/<model_name>/grid_value/<YYYY-MM-DD>/<custom_name>/by_z/grid_values_time_<T>.txt
```


The `CBM_FEM_Comparison/compare_grid_values.py` script computes RMSE and relative RMSE between CBM and FEM solutions.



Edit the `main()` function in `compare_grid_values.py` to set:

- `abs_path`: base directory path
- `file1_path`: path to FEM result file (relative to `abs_path`)
- `file2_path`: path to CBM result file (relative to `abs_path`)
- `solver1_type`: `'fem'` or `'cbm'`
- `solver2_type`: `'fem'` or `'cbm'`
---

