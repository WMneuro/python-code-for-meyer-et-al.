# Meyer et al. Python Codebase

Python codebase for organizing, processing, analyzing, and visualizing experimental data associated with the Meyer et al. research project.

The goal is to convert existing MATLAB analysis workflows into a modular Python package with a command-line interface (CLI). A manifest file will be used to organize experimental datasets and specify file locations.

## Project Goals

- Convert existing lab MATLAB analysis scripts into Python.
- Provide a command-line interface for running analysis workflows.
- Generate analyses, figures, and results.

## Technologies

- **Python 3.12**
- **NumPy** 
- **Matplotlib** 
- **Pynapple** 
- **Pandas** 
- **PyYAML** 

## Project Structure

```text
.
├── src/                 # Python package source code
├── tests/               # Automated tests
├── examples/            # Example manifests and usage
├── docs/                # Project documentation
├── data/                # Local experimental data (not tracked)
├── outputs/             # Generated results and figures
├── pyproject.toml        # Project configuration and dependencies
└── uv.lock               # Locked dependency versions
```

*The project structure is under development.*

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for Python environment and dependency management.

Clone the repository:

```bash
git clone https://github.com/WMneuro/python-code-for-meyer-et-al.