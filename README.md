# DiffBlade

![tests](https://github.com/pascalsto/fan-blade/actions/workflows/tests.yml/badge.svg)

The goal of the project is to build a finite element solver for a rotating fan blade, modeled as a beam, to compute its natural frequencies over rotational speed (Campbell diagram). Later phases add flutter analysis and a differentiable implementation in PyTorch. 

## Installation

```bash
git clone https://github.com/pascalsto/fan-blade.git
cd fan-blade
conda create -n fan-blade python=3.12
conda activate fan-blade
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest
```