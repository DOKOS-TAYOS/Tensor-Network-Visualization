<p align="center">
  <img
    src="https://raw.githubusercontent.com/DOKOS-TAYOS/Tensor-Network-Visualization/main/images/tensor_network_visualization_logo.png"
    alt="Tensor-Network-Visualization logo"
    width="420"
  >
</p>

<p align="center"><em>Logo:</em> original project artwork by Alejandro Mata Ali; covered by the same MIT license as this repository.</p>

# Tensor-Network-Visualization

[![CI](https://github.com/DOKOS-TAYOS/Tensor-Network-Visualization/actions/workflows/ci.yml/badge.svg)](https://github.com/DOKOS-TAYOS/Tensor-Network-Visualization/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/tensor-network-visualization.svg)](https://pypi.org/project/tensor-network-visualization/)
[![Python versions](https://img.shields.io/pypi/pyversions/tensor-network-visualization.svg)](https://pypi.org/project/tensor-network-visualization/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Minimal Matplotlib visualizations for TensorKrowch, TensorNetwork, Quimb, TeNPy, and traced
PyTorch/NumPy `einsum` tensor networks.

## Gallery

These are exports generated with the library and the repository demos.

<p align="center">
  <img
    src="https://raw.githubusercontent.com/DOKOS-TAYOS/Tensor-Network-Visualization/main/images/gallery/cubic_peps_3d.png"
    alt="Cubic PEPS 3D tensor network visualization"
    width="230"
  >
  <img
    src="https://raw.githubusercontent.com/DOKOS-TAYOS/Tensor-Network-Visualization/main/images/gallery/mera_2d.png"
    alt="MERA 2D tensor network visualization with labels"
    width="230"
  >
  <img
    src="https://raw.githubusercontent.com/DOKOS-TAYOS/Tensor-Network-Visualization/main/images/gallery/tubular_grid_3d.png"
    alt="Tubular 3D tensor network visualization"
    width="230"
  >
</p>

<p align="center">
  <img
    src="https://raw.githubusercontent.com/DOKOS-TAYOS/Tensor-Network-Visualization/main/images/gallery/network_controls.png"
    alt="MPS with controls, tensor labels, and index labels"
    width="230"
  >
  <img
    src="https://raw.githubusercontent.com/DOKOS-TAYOS/Tensor-Network-Visualization/main/images/gallery/tensor_elements_phase.png"
    alt="Tensor elements phase visualization"
    width="230"
  >
  <img
    src="https://raw.githubusercontent.com/DOKOS-TAYOS/Tensor-Network-Visualization/main/images/gallery/tensor_elements_controls.png"
    alt="Tensor elements view with the full control menus"
    width="230"
  >
</p>

## Why This Exists

Tensor-network libraries expose different Python objects. This package gives them a small shared
visualization API so you can inspect structure, tensor values, contraction playback, and normalized
graph exports without rewriting plotting code for every backend.

The common entry points are:

```python
show_tensor_network(...)
show_tensor_elements(...)
show_tensor_comparison(...)
translate_tensor_network(...)
normalize_tensor_network(...)
export_tensor_network_snapshot(...)
```

If you want code for another backend rather than a figure, `translate_tensor_network(...)` can turn
supported TensorKrowch, TensorNetwork, Quimb, TeNPy, and traced `einsum` inputs into executable
Python for `tensornetwork`, `quimb`, `einsum`, or `tensorkrowch`.

## Install

- PyPI package name: `tensor-network-visualization`
- Import package: `tensor_network_viz`
- Requires Python 3.11 or newer.

**Commands:** [Published package](#published-package) · [First figure](#basic-usage) · [Repository demos](#demo-gallery) · [Documentation](#documentation).

### Published package

Start in a new project directory. Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install tensor-network-visualization
.\.venv\Scripts\python.exe -c "import tensor_network_viz; print('Import OK')"
```

Linux/Bash:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install tensor-network-visualization
.venv/bin/python -c "import tensor_network_viz; print('Import OK')"
```

The base install only depends on NumPy, Matplotlib and NetworkX. The final
command should print Import OK. Stop if installation fails. The following
examples use this environment; save each ordinary Python example as a
separate file and invoke it with the environment's Python interpreter.

For interactive Jupyter figures, use Python 3.11.5 or newer (required by the
patched Soup Sieve dependency). Install the extra into the environment you
will use as the notebook kernel:

```powershell
.\.venv\Scripts\python.exe -m pip install "tensor-network-visualization[jupyter]"
```

```bash
.venv/bin/python -m pip install "tensor-network-visualization[jupyter]"
```

Install only the backend extras you need. See [installation](docs/installation.md)
for all extras, Jupyter setup and source installations. Repository demo scripts
are not assumed to be available in the published wheel.

## Basic Usage

### NumPy `einsum` trace (base install)

This example uses only base dependencies and a NumPy-backed `EinsumTrace`. Save it as `first_figure.py` in the project directory.

```python
import numpy as np
from tensor_network_viz import EinsumTrace, PlotConfig, einsum, show_tensor_network

trace = EinsumTrace()
a = np.ones((2, 3), dtype=float)
x = np.array([1.0, -0.5, 0.25], dtype=float)

trace.bind("A", a)
trace.bind("x", x)
einsum("ab,b->a", a, x, trace=trace, backend="numpy")

fig, ax = show_tensor_network(
    trace,
    config=PlotConfig(show_tensor_labels=True, hover_labels=True),
    show=False,
)
fig.savefig("einsum-network.png", bbox_inches="tight")
```

Run the saved script with the same environment:

```powershell
.\.venv\Scripts\python.exe first_figure.py
```

```bash
.venv/bin/python first_figure.py
```

The expected result is `einsum-network.png` in the current directory. Use a
new directory if you want to keep an earlier figure.

### TensorKrowch

Install the TensorKrowch extra (see [Installation](docs/installation.md) for details):

```powershell
.\.venv\Scripts\python.exe -m pip install "tensor-network-visualization[tensorkrowch]"
```

```bash
.venv/bin/python -m pip install "tensor-network-visualization[tensorkrowch]"
```

```python
import tensorkrowch as tk
from tensor_network_viz import PlotConfig, show_tensor_network

network = tk.TensorNetwork(name="demo")
left = tk.Node(shape=(2, 2), axes_names=("a", "b"), name="L", network=network)
right = tk.Node(shape=(2, 2), axes_names=("b", "c"), name="R", network=network)
left["b"] ^ right["b"]

fig, ax = show_tensor_network(
    network,
    config=PlotConfig(show_tensor_labels=True, show_index_labels=False),
    show=False,
)
fig.savefig("tensorkrowch-network.png", bbox_inches="tight")
```

Use `show=False` when you want to save or customize the figure yourself. Use
`show_controls=False` when you want a clean static figure with no embedded Matplotlib controls.

For an independent notebook example, select the prepared Python environment as
its kernel. Use this recipe (base NumPy trace with interactive figures):

```python
%pip install "tensor-network-visualization[jupyter]"
```

If you just installed that extra in the current kernel, restart the kernel once. Then, in the
first plotting cell:

```python
%matplotlib widget

import numpy as np
from tensor_network_viz import EinsumTrace, PlotConfig, einsum, show_tensor_network

trace = EinsumTrace()
a = np.ones((2, 3))
x = np.ones(3)
trace.bind("A", a)
trace.bind("x", x)
einsum("ab,b->a", a, x, trace=trace, backend="numpy")
fig, ax = show_tensor_network(
    trace,
    config=PlotConfig(show_tensor_labels=True, hover_labels=True),
)
```

See [Installation](docs/installation.md) and [User Guide](docs/guide.md) for details.

## Documentation

- [Installation](docs/installation.md): virtual environments, optional extras, Jupyter, and local
  editable installs.
- [API Reference](docs/api.md): public functions, configuration objects, snapshots, exceptions, and
  logging.
- [User Guide](docs/guide.md): workflows, notebooks, exports, layouts, tensor inspection,
  comparisons, snapshots, and performance tips.
- [Layout Algorithms](docs/algorithms.md): node placement and free-edge direction rules in 2D and
  3D.
- [Backend Examples](docs/backends.md): copy-paste examples for TensorKrowch, TensorNetwork, Quimb,
  TeNPy, and `einsum`.
- [Troubleshooting](docs/troubleshooting.md): common install, Jupyter, Matplotlib, backend, and data
  issues.
- [Repository Examples](examples/README.md): command-line demo launcher and example catalog.
- [Demo Commands](commands.md): copy-paste commands for every repository demo.

## Demo Gallery

### Install the source checkout for demos

These scripts live in the repository. Use a new checkout (not the published
package directory). This theme comparison builds a small Quimb network, so install the Quimb extra.

```powershell
git clone https://github.com/DOKOS-TAYOS/Tensor-Network-Visualization.git
cd Tensor-Network-Visualization
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[quimb]"
.\.venv\Scripts\python.exe examples/run_demo.py themes overview --view 2d
```

```bash
git clone https://github.com/DOKOS-TAYOS/Tensor-Network-Visualization.git
cd Tensor-Network-Visualization
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[quimb]"
.venv/bin/python examples/run_demo.py themes overview --view 2d
```

The last command opens the theme comparison figure; close it to finish.
For the remaining repository commands, activate this environment or invoke
its Python interpreter explicitly. Install matching backend extras from
[installation](docs/installation.md) before engine-specific or translation demos.
For development, install the dev extra and run the documented test suite.

The repository examples are organized around the same launcher:

```bash
python examples/run_demo.py <group> <demo>
```

The gallery includes backend demos for TensorKrowch, TensorNetwork, Quimb, TeNPy, and `einsum`,
plus three focused groups:

- `themes overview`: compares the `PlotConfig` visual presets for tensor-network figures.
- `themes tensor_elements`: compares the `TensorElementsConfig` presets for `show_tensor_elements(...)`
  and the linked tensor inspector.
- `placements`: shows object, list, 2D grid, 3D grid, manual positions, manual schemes, and named
  index inputs.
- `geometry`: renders larger irregular, incomplete, triangular, pyramidal, circular, and
  disconnected networks.

There is also a dedicated translation demo:

```bash
python examples/translate_demo.py --source-engine tensornetwork --target-engine quimb --example mps
```

It generates Python code for the translated tensor network and can render the original and
translated versions side by side for comparison.

For batch checks, use:

```bash
python examples/run_all_examples.py --group engines --views 2d --list
python examples/run_all_examples.py --group all --views 2d --output-dir .tmp/examples
```

## Project Links

- [License](LICENSE) (MIT)
- [Third-party licenses](THIRD_PARTY_LICENSES.md)
- [Changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md)
- [Code of Conduct](CODE_OF_CONDUCT.md)
- [Citation](CITATION.cff)
- [Issues](https://github.com/DOKOS-TAYOS/Tensor-Network-Visualization/issues)
- [Repository](https://github.com/DOKOS-TAYOS/Tensor-Network-Visualization)