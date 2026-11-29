# Effective Utility-Driven Spatial Segregation and Its Impact on Cooperation Evolution: A Cultural Weight-Dependent Perspective

Official **FLAME GPU 2 (`pyflamegpu`)** implementation for:

> Jinjin Wang, Jingjing Sun, Yuyou Chen (2025). *Effective utility-driven spatial segregation and its impact on cooperation evolution: A cultural weight-dependent perspective*. **Chaos, Solitons and Fractals**, 199, 116796.  
> DOI: [10.1016/j.chaos.2025.116796](https://doi.org/10.1016/j.chaos.2025.116796)

All simulations—including large-scale ensemble parameter sweeps, $(b, K_C)$ phase diagrams, multi-group cultural analyses, and spatial snapshots—are unified on **FLAME GPU 2 (`pyflamegpu`)**.

---

## Repository Structure / 项目结构

```text
culture_flame2/
├── src/                                  # Unified FLAME GPU 2 core (zero duplicated kernels)
│   ├── cuda_kernels.py                   # CUDA RTC kernels (4-phase game + 2-group / 4-group metrics)
│   ├── host_functions.py                 # InitFunction & StepFunction (ensemble + snapshot history)
│   ├── model.py                          # FLAME GPU 2 model builder & single-run snapshot runner
│   ├── ensemble_runner.py                # Generic CUDAEnsemble parameter-sweep engine
│   └── log_processor.py                  # Steady-state aggregation, SEM, and susceptibility (Eq. 5)
├── experiments/                          # Paper-aligned simulation entry points
│   ├── run_fig1_2_6_main_scan.py         # Sec. 4.1, 4.2, 4.6 -> Figs. 1, 2, 6 (and Fig. 3)
│   ├── run_fig3_group2_scan.py           # Sec. 4.3 -> Fig. 3 (2 cultural groups)
│   ├── run_fig4_phase_diagram.py         # Sec. 4.4 -> Fig. 4 ((b, K_C) phase diagrams)
│   ├── run_fig5_snapshots_2type.py       # Sec. 4.5 -> Fig. 5 (2-type spatial snapshots)
│   ├── run_figA7_group4_scan.py          # Appendix A.1 -> Fig. A.7 (4 cultural groups)
│   └── run_figA8_snapshots_4type.py      # Appendix A.2 -> Fig. A.8 (4-type spatial snapshots)
└── plotting/                             # Paper-aligned figure generation scripts
    ├── style.py                          # Shared publication style & I/O helpers
    ├── plot_fig1_2_6_main.py             # Generates Figs. 1(a,b), 2(a,b), 6(a,b)
    ├── plot_fig3_group2.py               # Generates Fig. 3(a,b)
    ├── plot_fig4_phase_diagram.py        # Generates Fig. 4(a,b)
    ├── plot_fig5_snapshots_2type.py      # Generates Fig. 5
    ├── plot_figA7_group4.py              # Generates Fig. A.7(a,b)
    └── plot_figA8_snapshots_4type.py     # Generates Fig. A.8
```

---

## Paper Figure-to-Code Map / 论文图表与代码对照表

| Paper Section | Figure | Experiment Script | Plotting Script |
| :--- | :--- | :--- | :--- |
| Sec. 4.1, 4.2, 4.6 | **Fig. 1, Fig. 2, Fig. 6** ($\langle f_C \rangle, \langle S \rangle, \chi_{f_C}, \chi_S, \langle f_{\mathrm{bound}} \rangle$, Boundary vs Bulk) | `experiments/run_fig1_2_6_main_scan.py` | `plotting/plot_fig1_2_6_main.py` |
| Sec. 4.3 | **Fig. 3** (Self-Interested $C < 0.5$ vs Other-Regarding $C \ge 0.5$) | `experiments/run_fig3_group2_scan.py` | `plotting/plot_fig3_group2.py` |
| Sec. 4.4 | **Fig. 4** ($(b, K_C)$ phase diagrams of $\langle S \rangle$ and $\langle f_{\mathrm{bound}} \rangle$) | `experiments/run_fig4_phase_diagram.py` | `plotting/plot_fig4_phase_diagram.py` |
| Sec. 4.5 | **Fig. 5** (Spatial snapshots, 2 cultural groups / 4 states) | `experiments/run_fig5_snapshots_2type.py` | `plotting/plot_fig5_snapshots_2type.py` |
| Appendix A.1 | **Fig. A.7** (4 cultural groups: SSI, WSI, WOR, SOR) | `experiments/run_figA7_group4_scan.py` | `plotting/plot_figA7_group4.py` |
| Appendix A.2 | **Fig. A.8** (Spatial snapshots, 4 cultural groups / 8 states) | `experiments/run_figA8_snapshots_4type.py` | `plotting/plot_figA8_snapshots_4type.py` |

---

## Requirements / 运行环境

- NVIDIA GPU with CUDA 12.x toolkit (`nvrtc`, `curand`, `nvJitLink`)
- Python 3.9–3.12
- Packages:

```bash
pip install --extra-index-url https://whl.flamegpu.com/whl/cuda120/ pyflamegpu
pip install numpy pandas matplotlib seaborn tqdm
```

---

## Quick Start / 运行命令

Run all commands from the repository root directory. Default parameters match Section 3 of the paper ($K=0.1, K_C=0.1, p_C=0.1, p_{s,m}=0.001, p_{c,m}=0.001$, $10{,}000$ MCS, $1{,}000$ runs, steady-state window $1{,}000$ MCS). You can override `--steps`, `--num_runs`, `--L_values`, or `--b_values` for fast testing.

```bash
# 1. Figs. 1, 2, and 6 (Main scan across L and b)
python experiments/run_fig1_2_6_main_scan.py
python plotting/plot_fig1_2_6_main.py

# 2. Fig. 3 (2 cultural weight groups, L=50)
python experiments/run_fig3_group2_scan.py
python plotting/plot_fig3_group2.py

# 3. Fig. 4 ((b, K_C) phase diagrams, L=50)
python experiments/run_fig4_phase_diagram.py
python plotting/plot_fig4_phase_diagram.py

# 4. Fig. 5 (Spatial snapshots, 2 cultural groups, L=50)
python experiments/run_fig5_snapshots_2type.py --steps 1000 --L 50 --b_values 1.2 1.8 7.0
python plotting/plot_fig5_snapshots_2type.py --steps 1000 --L 50 --b_values 1.2 1.8 7.0

# 5. Fig. A.7 (4 cultural weight groups, L=50)
python experiments/run_figA7_group4_scan.py
python plotting/plot_figA7_group4.py

# 6. Fig. A.8 (Spatial snapshots, 4 cultural groups, L=50)
python experiments/run_figA8_snapshots_4type.py --steps 1000 --L 50 --b_values 1.2 1.8 7.0
python plotting/plot_figA8_snapshots_4type.py --steps 1000 --L 50 --b_values 1.2 1.8 7.0
```

---

## Citation / 引用

```bibtex
@article{Wang2025Chaos,
  title   = {Effective utility-driven spatial segregation and its impact on cooperation evolution: A cultural weight-dependent perspective},
  author  = {Jinjin Wang and Jingjing Sun and Yuyou Chen},
  journal = {Chaos, Solitons and Fractals},
  volume  = {199},
  pages   = {116796},
  year    = {2025},
  doi     = {10.1016/j.chaos.2025.116796}
}
```
