# FWI-byhand

An educational example of 2D acoustic full-waveform inversion (FWI) with a
hand-coded discrete adjoint method, implemented in Python and C++.

The examples generate synthetic observations from a constant background with
positive and negative Gaussian velocity anomalies, then invert from a homogeneous
initial model. No external seismic dataset or GPU is required.

## Features

- Time-domain finite-difference acoustic wave propagation with damping boundaries.
- Explicit discrete adjoint gradient and a central finite-difference gradient check.
- Multi-source waveform least-squares objective.
- Gaussian-smoothed, normalized descent direction, bounded velocity updates, and
  backtracking based on a decrease in the waveform objective.
- Model snapshots and convergence diagnostics.

Backtracking seeks a descending step; it does not guarantee avoidance of cycle
skipping or convergence to the globally correct model.

## Files

| File | Description |
| --- | --- |
| `adjoint_methods.py` | NumPy/SciPy implementation with Matplotlib figures and NumPy outputs. |
| `adjoint_methods_Cplus.cpp` | Standalone C++ implementation with CSV model and loss outputs. |
| `requirements.txt` | Python dependencies. |

## Example configuration

| Parameter | Value |
| --- | --- |
| Physical model grid | 81 horizontal by 61 vertical grid points |
| Grid spacing | 20 m in both directions |
| Time step / samples | 0.0019 s / 500 |
| Ricker peak frequency | 5 Hz |
| Sources / receivers per source | 7 / 66 |
| Initial velocity | 2000 m/s |
| Velocity bounds | 1500–3000 m/s |
| Default inversion iterations | 25 |

The two implementations are provided as separate examples. Numerical equivalence
between them has not been established.

## Run the Python example

Install the dependencies in your Python environment:

```bash
python -m pip install -r requirements.txt
python adjoint_methods.py --iterations 25 --no-show
```

To open interactive figures, omit `--no-show`. To choose a result directory:

```bash
python adjoint_methods.py --iterations 25 --no-show --outdir fwi_results
```

The program first prints a single-source directional gradient check. It then runs
the inversion and writes velocity arrays, observed data, loss history, and figures
to the output directory. Snapshots are saved every five iterations and on the final
iteration if reached.

## Build and run the C++ example

Using a C++17-capable GNU compiler on Linux:

```bash
g++ -O3 -std=c++17 adjoint_methods_Cplus.cpp -o fwi_cpp
./fwi_cpp
```

With a compatible MinGW compiler in Windows PowerShell:

```powershell
g++ -O3 -std=c++17 adjoint_methods_Cplus.cpp -o fwi_cpp.exe
.\fwi_cpp.exe
```

The C++ program uses the standard library and writes CSV files to its current
working directory. Change the `ITER` constant in the source to adjust its default
iteration count.

## Scope

This is a small synthetic example for studying forward modeling, adjoint
derivatives, and local inversion. It is not a validated field-data processing
workflow. Generated observations and predictions use matched numerical physics.

## License

MIT. See [LICENSE](LICENSE).
