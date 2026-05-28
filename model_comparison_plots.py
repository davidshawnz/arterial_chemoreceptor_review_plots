"""
Generates steady-state and dynamic firing-rate comparison plots for five
published arterial chemoreceptor models (Ursino 2000, Magosso 2001, Ursino 2002,
Virkki 2007 and Yamamoto (1979) against digitised experimental
data. Figures are saved as PNG files to the model_comparison_plots/ subdirectory.
"""

import os
import opencor as oc
import numpy as np
import matplotlib

# Use a non-GUI backend because this script only saves figures to disk.
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd

# Paths
this_dir_path = os.path.dirname(os.path.abspath(__file__))
cellml_path = os.path.join(this_dir_path, 'arterial_chemoreceptor_models.cellml')
output_file_path = os.path.join(this_dir_path, 'model_comparison_plots')
if not os.path.exists(output_file_path):
    os.makedirs(output_file_path)
exp_data_dir = os.path.join(this_dir_path, 'experimental_data')

# Plot formatting
label_size = 14
text_size = 16
legend_fontsize = 12
x_marker_size = 10
plus_marker_size = 13
o_marker_size = 6
yama_line = (0, (3, 1, 1, 1, 1, 1))

# Simulation inputs
tau_zh_val_adj = 1100

dyn_40_93_hyperox = [
    ('environment/opt_CO2_base', 'environment/opt_CO2_40_93', 'environment/PaO2_base'),
    (0, 1, 300)
]
dyn_40_120_40_120_hyperox = [
    ('environment/opt_CO2_base', 'environment/opt_CO2_40_120_40_120', 'environment/PaO2_base'),
    (0, 1, 300)
]
dyn_PaCO2_PaO2_sim = [
    ('environment/opt_CO2_base', 'environment/opt_CO2_sim',
     'environment/opt_O2_base', 'environment/opt_O2_sim'),
    (0, 1, 0, 1)
]
dyn_PaCO2_26_57_26_hyperox = [
    ('environment/opt_CO2_base', 'environment/opt_CO2_26_57_26', 'environment/PaO2_base'),
    (0, 1, 400)
]
dyn_PaCO2_26_57_26_hypox = [
    ('environment/opt_CO2_base', 'environment/opt_CO2_26_57_26', 'environment/PaO2_base'),
    (0, 1, 44)
]

PaCO2_levels = np.linspace(10, 80, 70)
PaO2_levels = np.linspace(10, 150, 140)
flow_levels = np.linspace(2.5e-11, 5e-10, 20)


# CellML model wrapper
def opencor_mod(cellml_path, start_time, end_time, interval,
                PaO2=None, PaCO2=None, flow=None, dyn=None,
                opt_tau_zh=None, tau_zh_val=None):

    simulation = oc.open_simulation(cellml_path)
    simulation.reset()

    data = simulation.data()
    data.set_starting_point(start_time)
    data.set_ending_point(end_time)
    data.set_point_interval(interval)

    if isinstance(dyn, list):
        names, values = dyn
        for var, val in zip(names, values):
            data.constants()[var] = val
    elif isinstance(PaCO2, (int, float)) and isinstance(PaO2, (int, float)):
        data.constants()['environment/PaCO2_base'] = float(PaCO2)
        data.constants()['environment/PaO2_base'] = float(PaO2)

    if isinstance(flow, (int, float)):  # specific to Virkki 2007
        data.constants()['virkki_2007/F'] = float(flow)

    if isinstance(opt_tau_zh, (int, float)):  # specific to Ursino 2002
        data.constants()['ursino_2002/opt_tau_zh'] = float(opt_tau_zh)

    if isinstance(tau_zh_val, (int, float)):  # specific to Ursino 2002
        data.constants()['ursino_2002/tau_zh_val'] = float(tau_zh_val)

    simulation.clear_results()
    simulation.run()
    results = simulation.results()

    ursino2000_fr = results.states()['ursino_2000/f_ac'].values()
    magosso2001_fr = results.algebraic()['magosso_2001/f_ac'].values()
    ursino2002_fr = results.algebraic()['ursino_2002/f_c'].values()
    virkki2007_fr = results.algebraic()['virkki_2007/f_ac'].values()

    time = np.arange(start_time, end_time + interval, interval)

    return time, ursino2000_fr, magosso2001_fr, ursino2002_fr, virkki2007_fr


# Yamamoto (1979) dynamic model
def yama_mod(T, CO2, DT=0.06, k_C=0.9943, k_A=0.9943, alpha_C=5, alpha_A=0.15):

    n_steps = sum(int(round(dur / DT)) for dur in T)
    t = np.arange(n_steps) * DT

    S = np.zeros(n_steps)
    idx = 0
    for dur, level in zip(T, CO2):
        n = int(round(dur / DT))
        S[idx:idx + n] = level
        idx += n

    C = np.zeros(n_steps)
    A = np.zeros(n_steps)
    for i in range(1, n_steps):
        dS_dt = (S[i] - S[i - 1]) / DT
        C[i] = k_C * C[i - 1] + dS_dt
        A[i] = k_A * A[i - 1] + S[i]

    E = alpha_C * C + alpha_A * A
    F = np.maximum(E, 0.0)

    return t, S, C, A, F


# Import experimental data
fitz1982_tab2_data = pd.read_csv(os.path.join(exp_data_dir, 'fitzgerald1982_tab2.csv'))
fitz1982_tab2_hyperoxia = fitz1982_tab2_data[fitz1982_tab2_data['condition'] == 'hyperoxia']
fitz1982_tab2_normoxia = fitz1982_tab2_data[fitz1982_tab2_data['condition'] == 'normoxia']
fitz1982_tab2_Shypoxia = fitz1982_tab2_data[fitz1982_tab2_data['condition'] == 'severe_hypoxia']

fitz1971_tab2_data = pd.read_csv(os.path.join(exp_data_dir, 'fitzgerald1971_tab2.csv'))
fitz1971_tab2_hyperoxia = fitz1971_tab2_data[fitz1971_tab2_data['condition'] == 'hyperoxia']
fitz1971_tab2_normoxia = fitz1971_tab2_data[fitz1971_tab2_data['condition'] == 'normoxia']
fitz1971_tab2_Shypoxia = fitz1971_tab2_data[fitz1971_tab2_data['condition'] == 'severe_hypoxia']

fitz1982_tab2o2_data = pd.read_csv(os.path.join(exp_data_dir, 'fitzgerald1982_tab2o2.csv'))
fitz1982_tab2o2_hypocapnia = fitz1982_tab2o2_data[fitz1982_tab2o2_data['condition'] == 'hypocapnia']
fitz1982_tab2o2_Mhypercapnia = fitz1982_tab2o2_data[fitz1982_tab2o2_data['condition'] == 'mild_hypercapnia']

fitz1971_tab2o2_data = pd.read_csv(os.path.join(exp_data_dir, 'fitzgerald1971_tab2o2.csv'))
fitz1971_tab2o2_hypocapnia = fitz1971_tab2o2_data[fitz1971_tab2o2_data['condition'] == 'hypocapnia']
fitz1971_tab2o2_Mhypercapnia = fitz1971_tab2o2_data[fitz1971_tab2o2_data['condition'] == 'mild_hypercapnia']

black1971_fig6a_data = pd.read_csv(os.path.join(exp_data_dir, 'black1971_fig6a.csv'))
black1971_fig6a_act = black1971_fig6a_data[black1971_fig6a_data['condition'] == 'ca_act']
black1971_fig6a_inh = black1971_fig6a_data[black1971_fig6a_data['condition'] == 'ca_inh']

black1971_fig3b_data = pd.read_csv(os.path.join(exp_data_dir, 'black1971_fig3b.csv'))

black1971_fig5a_data = pd.read_csv(os.path.join(exp_data_dir, 'black1971_fig5a.csv'))

lahiri1982_fig5_data = pd.read_csv(os.path.join(exp_data_dir, 'lahiri1982_fig5.csv'))
lahiri1982_fig5_hyper = lahiri1982_fig5_data[lahiri1982_fig5_data['condition'] == 'hyperoxia']
lahiri1982_fig5_hypo = lahiri1982_fig5_data[lahiri1982_fig5_data['condition'] == 'hypoxia']


# Steady-state simulation parameters
start_time = 0
end_time = 60
interval = 0.01


# Steady-state PaO2 response
def compute_O2_ss_fr(PaO2_levels, PaCO2):
    ursino2000_all = []
    magosso2001_all = []
    ursino2002_all = []
    virkki2007_all = []
    magosso2001_traces = []
    time_values = None

    for PaO2 in PaO2_levels:
        time, ursino2000_fr, magosso2001_fr, ursino2002_fr, virkki2007_fr = opencor_mod(
            cellml_path, start_time, end_time, interval, PaO2=PaO2, PaCO2=PaCO2
        )
        time_values = time
        ursino2000_all.append(ursino2000_fr[-1])
        magosso2001_all.append(magosso2001_fr[-1])
        magosso2001_traces.append(magosso2001_fr)
        ursino2002_all.append(ursino2002_fr[-1])
        virkki2007_all.append(virkki2007_fr[-1])

    return time_values, ursino2000_all, magosso2001_all, magosso2001_traces, ursino2002_all, virkki2007_all


time_O2_hypocap, ursino2000_O2_hypocap, magosso2001_O2_hypocap, _, ursino2002_O2_hypocap, virkki2007_O2_hypocap = compute_O2_ss_fr(PaO2_levels, PaCO2=30)
time_O2_hypercap, ursino2000_O2_hypercap, magosso2001_O2_hypercap, _, ursino2002_O2_hypercap, virkki2007_O2_hypercap = compute_O2_ss_fr(PaO2_levels, PaCO2=65)

fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

axs[0].plot(fitz1982_tab2o2_hypocapnia['o2'], fitz1982_tab2o2_hypocapnia['fr'].values/25*100,
            linestyle='None', color='grey', marker='x', markersize=x_marker_size,
            label='Fitzgerald et al. (1982)')
axs[0].plot(fitz1971_tab2o2_hypocapnia['o2'], fitz1971_tab2o2_hypocapnia['fr_perc'].values,
            linestyle='None', color='grey', marker='+', markersize=plus_marker_size,
            label='Fitzgerald et al. (1971)')
axs[0].plot(PaO2_levels, np.array(ursino2000_O2_hypocap) / 20 * 100, '-', color='black', label='Ursino et al. (2000)')
axs[0].plot(PaO2_levels, np.array(magosso2001_O2_hypocap) / 20 * 100, '--', color='black', label='Magosso et al. (2001)')
axs[0].plot(PaO2_levels, np.array(ursino2002_O2_hypocap) / 20 * 100, '-.', color='black', label='Ursino et al. (2002)')
axs[0].plot(PaO2_levels, np.array(virkki2007_O2_hypocap) / 25 * 100, ':', color='black', label='Virkki et al. (2007)')
axs[0].set_xlabel('PaO$_{2}$ (mmHg)', size=label_size)
axs[0].set_ylabel('Steady-state firing rate of maximum (%)', size=label_size)
axs[0].set_xlim(0, 160)
axs[0].set_xticks(range(0, 141, 20))
axs[0].set_ylim(-5, 110)
axs[0].text(0.02, 0.97, 'A', transform=axs[0].transAxes, fontsize=text_size, fontweight='bold', va='top', ha='left')
axs[0].text(0.1, 0.97, 'PaCO$_2$ 30 mmHg', transform=axs[0].transAxes, fontsize=text_size, va='top', ha='left')
axs[0].tick_params(axis='both', labelsize=label_size)
axs[0].legend(frameon=True, loc='upper right', fontsize=legend_fontsize)

axs[1].plot(fitz1982_tab2o2_Mhypercapnia['o2'], fitz1982_tab2o2_Mhypercapnia['fr'].values/25*100,
            linestyle='None', color='grey', marker='x', markersize=x_marker_size,
            label='Fitzgerald et al. (1982)')
axs[1].plot(fitz1971_tab2o2_Mhypercapnia['o2'], fitz1971_tab2o2_Mhypercapnia['fr_perc'].values,
            linestyle='None', color='grey', marker='+', markersize=plus_marker_size,
            label='Fitzgerald et al. (1971)')
axs[1].plot(PaO2_levels, np.array(ursino2000_O2_hypercap) / 20 * 100, '-', color='black', label='Ursino et al. (2000)')
axs[1].plot(PaO2_levels, np.array(magosso2001_O2_hypercap) / 20 * 100, '--', color='black', label='Magosso et al. (2001)')
axs[1].plot(PaO2_levels, np.array(ursino2002_O2_hypercap) / 20 * 100, '-.', color='black', label='Ursino et al. (2002)')
axs[1].plot(PaO2_levels, np.array(virkki2007_O2_hypercap) / 25 * 100, ':', color='black', label='Virkki et al. (2007)')
axs[1].set_xlabel('PaO$_{2}$ (mmHg)', size=label_size)
axs[1].set_xlim(0, 160)
axs[1].set_xticks(range(0, 141, 20))
axs[1].set_ylim(-5, 110)
axs[1].text(0.02, 0.97, 'B', transform=axs[1].transAxes, fontsize=text_size, fontweight='bold', va='top', ha='left')
axs[1].text(0.1, 0.1, 'PaCO$_2$ 65 mmHg', transform=axs[1].transAxes, fontsize=text_size, va='top', ha='left')
axs[1].tick_params(axis='both', labelsize=label_size)
axs[1].legend(frameon=True, loc='upper right', fontsize=legend_fontsize)

plt.tight_layout()
plt.subplots_adjust(wspace=0.1)
plt.savefig(os.path.join(output_file_path, 'PaO2_ss_fr_subplots.png'), dpi=300)


# Steady-state PaCO2 response
def compute_CO2_ss_fr(PaCO2_levels, PaO2):
    ursino2000_all = []
    magosso2001_all = []
    ursino2002_all = []
    virkki2007_all = []

    for PaCO2 in PaCO2_levels:
        time, ursino2000_fr, magosso2001_fr, ursino2002_fr, virkki2007_fr = opencor_mod(
            cellml_path, start_time, end_time, interval, PaO2=PaO2, PaCO2=PaCO2
        )
        ursino2000_all.append(ursino2000_fr[-1])
        magosso2001_all.append(magosso2001_fr[-1])
        ursino2002_all.append(ursino2002_fr[-1])
        virkki2007_all.append(virkki2007_fr[-1])

    return ursino2000_all, magosso2001_all, ursino2002_all, virkki2007_all


ursino2000_CO2_hypo, magosso2001_CO2_hypo, ursino2002_CO2_hypo, virkki2007_CO2_hypo = compute_CO2_ss_fr(PaCO2_levels, PaO2=50)
ursino2000_CO2_normo, magosso2001_CO2_normo, ursino2002_CO2_normo, virkki2007_CO2_normo = compute_CO2_ss_fr(PaCO2_levels, PaO2=100)

fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

axs[0].plot(fitz1982_tab2_normoxia['co2'], fitz1982_tab2_normoxia['fr'].values/25*100,
            linestyle='None', color='grey', marker='x', markersize=x_marker_size,
            label='Fitzgerald et al. (1982)')
axs[0].plot(fitz1971_tab2_normoxia['co2'], fitz1971_tab2_normoxia['fr_perc'].values,
            linestyle='None', color='grey', marker='+', markersize=plus_marker_size,
            label='Fitzgerald et al. (1971)')
axs[0].plot(PaCO2_levels, np.array(ursino2000_CO2_normo) / 20 * 100, '-', color='black', label='Ursino et al. (2000)')
axs[0].plot(PaCO2_levels, np.array(magosso2001_CO2_normo) / 20 * 100, '--', color='black', label='Magosso et al. (2001)')
axs[0].plot(PaCO2_levels, np.array(ursino2002_CO2_normo) / 20 * 100, '-.', color='black', label='Ursino et al. (2002)')
axs[0].plot(PaCO2_levels, np.array(virkki2007_CO2_normo) / 25 * 100, ':', color='black', label='Virkki et al. (2007)')
axs[0].set_xlabel('PaCO$_{2}$ (mmHg)', size=label_size)
axs[0].set_ylabel('Steady-state firing rate of maximum (%)', size=label_size)
axs[0].set_xlim(0, 90)
axs[0].set_ylim(-5, 110)
axs[0].text(0.02, 0.97, 'A', transform=axs[0].transAxes, fontsize=text_size, fontweight='bold', va='top', ha='left')
axs[0].text(0.6, 0.97, 'PaO$_2$ 100 mmHg', transform=axs[0].transAxes, fontsize=text_size, va='top', ha='left')
axs[0].tick_params(axis='both', labelsize=label_size)
axs[0].legend(frameon=True, loc='upper left', bbox_to_anchor=(0.05, 1), fontsize=legend_fontsize)

axs[1].plot(fitz1982_tab2_Shypoxia['co2'], fitz1982_tab2_Shypoxia['fr'].values/25*100,
            linestyle='None', color='grey', marker='x', markersize=x_marker_size,
            label='Fitzgerald et al. (1982)')
axs[1].plot(fitz1971_tab2_Shypoxia['co2'], fitz1971_tab2_Shypoxia['fr_perc'].values,
            linestyle='None', color='grey', marker='+', markersize=plus_marker_size,
            label='Fitzgerald et al. (1971)')
axs[1].plot(PaCO2_levels, np.array(ursino2000_CO2_hypo) / 20 * 100, '-', color='black', label='Ursino et al. (2000)')
axs[1].plot(PaCO2_levels, np.array(magosso2001_CO2_hypo) / 20 * 100, '--', color='black', label='Magosso et al. (2001)')
axs[1].plot(PaCO2_levels, np.array(ursino2002_CO2_hypo) / 20 * 100, '-.', color='black', label='Ursino et al. (2002)')
axs[1].plot(PaCO2_levels, np.array(virkki2007_CO2_hypo) / 25 * 100, ':', color='black', label='Virkki et al. (2007)')
axs[1].set_xlabel('PaCO$_{2}$ (mmHg)', size=label_size)
axs[1].set_xlim(0, 90)
axs[1].set_ylim(-5, 110)
axs[1].text(0.02, 0.97, 'B', transform=axs[1].transAxes, fontsize=text_size, fontweight='bold', va='top', ha='left')
axs[1].text(0.1, 0.97, 'PaO$_2$ 50 mmHg', transform=axs[1].transAxes, fontsize=text_size, va='top', ha='left')
axs[1].tick_params(axis='both', labelsize=label_size)
axs[1].legend(frameon=True, loc='lower right', bbox_to_anchor=(1.01, -0.01), fontsize=legend_fontsize)

plt.tight_layout()
plt.subplots_adjust(wspace=0.1)
plt.savefig(os.path.join(output_file_path, 'PaCO2_ss_fr_subplots.png'), dpi=300)


# Dynamic PaCO2 step: 40 → 93 mmHg (Black et al., 1971, Fig. 6a)
start_time = 0
end_time = 110
interval = 0.01

time, ursino2000_fr, magosso2001_fr, ursino2002_fr, virkki2007_fr = opencor_mod(
    cellml_path, start_time, end_time, interval,
    dyn=dyn_40_93_hyperox, tau_zh_val=tau_zh_val_adj
)
time, ursino2000_fr_inh, magosso2001_fr_inh, ursino2002_fr_inh, virkki2007_fr_inh = opencor_mod(
    cellml_path, start_time, end_time, interval,
    dyn=dyn_40_93_hyperox, opt_tau_zh=0, tau_zh_val=tau_zh_val_adj
)

time_yama, _, _, _, yama_fr_act = yama_mod(T=[10, 50], CO2=[0, 0.2])
time_yama, _, _, _, yama_fr_inh = yama_mod(T=[10, 50], CO2=[0, 0.2], alpha_C=0)

cutoff_index = np.searchsorted(time, 50)
time_cut = time[cutoff_index:] - 50

ursino2000_fr_cut = ursino2000_fr[cutoff_index:]
magosso2001_fr_cut = magosso2001_fr[cutoff_index:]
ursino2002_fr_cut = ursino2002_fr[cutoff_index:]
virkki2007_fr_cut = virkki2007_fr[cutoff_index:]

ursino2000_fr_inh_cut = ursino2000_fr_inh[cutoff_index:]
magosso2001_fr_inh_cut = magosso2001_fr_inh[cutoff_index:]
ursino2002_fr_inh_cut = ursino2002_fr_inh[cutoff_index:]
virkki2007_fr_inh_cut = virkki2007_fr_inh[cutoff_index:]

PaCO2_times = [0, 10, 60]
PaCO2_values_dyn = [40, 40, 93]

fig, axs = plt.subplots(3, 1, figsize=(8, 12), sharex=True, gridspec_kw={'height_ratios': [0.5, 1.5, 1.5]})

axs[0].step(PaCO2_times, PaCO2_values_dyn, linestyle='-', color='black')
axs[0].set_ylabel('PaCO$_2$\n(mmHg)', size=label_size)
axs[0].set_ylim([0, 100])
axs[0].set_xlim([0, 60])
axs[0].set_yticks([40, 93])
axs[0].text(0.02, 0.97, 'A', transform=axs[0].transAxes, fontsize=text_size, fontweight='bold', va='top', ha='left')

axs[1].plot(black1971_fig6a_act['time'], black1971_fig6a_act['fr'],
            linestyle='None', color='grey', marker='o', markersize=o_marker_size,
            label='Black et al. (1971)')
axs[1].plot(time_yama, yama_fr_act, label='Yamamoto et al. (1979)', linestyle=yama_line, color='black')
axs[1].plot(time_cut, ursino2000_fr_cut, label='Ursino et al. (2000)', linestyle='-', color='black')
axs[1].plot(time_cut, magosso2001_fr_cut, label='Magosso et al. (2001)', linestyle='--', color='black')
axs[1].plot(time_cut, ursino2002_fr_cut, label='Ursino et al. (2002)', linestyle='-.', color='black')
axs[1].plot(time_cut, virkki2007_fr_cut, label='Virkki et al. (2007)', linestyle=':', color='black')
axs[1].set_ylabel('Firing rate (s$^{-1}$)', size=label_size)
axs[1].legend(frameon=True, fontsize=legend_fontsize)
axs[1].text(0.02, 0.97, 'B', transform=axs[1].transAxes, fontsize=text_size, fontweight='bold', va='top', ha='left')
axs[1].text(0.10, 0.97, 'Active carbonic anhydrase', transform=axs[1].transAxes, fontsize=text_size, va='top', ha='left')
axs[1].set_ylim(-1, 22)

axs[2].plot(black1971_fig6a_inh['time'], black1971_fig6a_inh['fr'],
            linestyle='None', color='grey', marker='o', markersize=o_marker_size,
            label='Black et al. (1971)')
axs[2].plot(time_yama, yama_fr_inh, label='Yamamoto et al. (1979)', linestyle=yama_line, color='black')
axs[2].plot(time_cut, ursino2000_fr_inh_cut, label='Ursino et al. (2000)', linestyle='-', color='black')
axs[2].plot(time_cut, magosso2001_fr_inh_cut, label='Magosso et al. (2001)', linestyle='--', color='black')
axs[2].plot(time_cut, ursino2002_fr_inh_cut, label='Ursino et al. (2002)', linestyle='-.', color='black')
axs[2].plot(time_cut, virkki2007_fr_inh_cut, label='Virkki et al. (2007)', linestyle=':', color='black')
axs[2].set_xlabel('Time (s)', size=label_size)
axs[2].set_ylabel('Firing rate (s$^{-1}$)', size=label_size)
axs[2].legend(frameon=True, fontsize=legend_fontsize)
axs[2].text(0.02, 0.97, 'C', transform=axs[2].transAxes, fontsize=text_size, fontweight='bold', va='top', ha='left')
axs[2].text(0.10, 0.97, 'Inhibited carbonic anhydrase', transform=axs[2].transAxes, fontsize=text_size, va='top', ha='left')
axs[2].set_ylim(-1, 22)

plt.tight_layout()
plt.savefig(os.path.join(output_file_path, 'PaCO2_dyn_fr_40_93.png'), dpi=300)


# Dynamic PaCO2 step: 26 → 57 → 26 mmHg (Lahiri et al., 1982, Fig. 5)
start_time = 0
end_time = 130
interval = 0.01

time, ursino2000_fr_hyper, magosso2001_fr_hyper, ursino2002_fr_hyper, virkki2007_fr_hyper = opencor_mod(
    cellml_path, start_time, end_time, interval,
    dyn=dyn_PaCO2_26_57_26_hyperox, tau_zh_val=tau_zh_val_adj
)
time, ursino2000_fr_hypo, magosso2001_fr_hypo, ursino2002_fr_hypo, virkki2007_fr_hypo = opencor_mod(
    cellml_path, start_time, end_time, interval,
    dyn=dyn_PaCO2_26_57_26_hypox, tau_zh_val=tau_zh_val_adj
)

time_yama, _, _, _, yama_fr_26 = yama_mod(T=[10, 40, 30], CO2=[-0.0525, 0.06375, -0.0525])

cutoff_index = np.searchsorted(time, 50)
time_cut = time[cutoff_index:] - 50

ursino2000_fr_hyper_cut = ursino2000_fr_hyper[cutoff_index:]
magosso2001_fr_hyper_cut = magosso2001_fr_hyper[cutoff_index:]
ursino2002_fr_hyper_cut = ursino2002_fr_hyper[cutoff_index:]
virkki2007_fr_hyper_cut = virkki2007_fr_hyper[cutoff_index:]

ursino2000_fr_hypo_cut = ursino2000_fr_hypo[cutoff_index:]
magosso2001_fr_hypo_cut = magosso2001_fr_hypo[cutoff_index:]
ursino2002_fr_hypo_cut = ursino2002_fr_hypo[cutoff_index:]
virkki2007_fr_hypo_cut = virkki2007_fr_hypo[cutoff_index:]

PaCO2_times = [0, 10, 50, 80]
PaCO2_values_dyn = [26, 26, 57, 26]

fig, axs = plt.subplots(3, 1, figsize=(8, 12), sharex=True, gridspec_kw={'height_ratios': [0.5, 1.5, 1.5]})

axs[0].step(PaCO2_times, PaCO2_values_dyn, linestyle='-', color='black')
axs[0].set_ylabel('PaCO$_2$\n(mmHg)', size=label_size)
axs[0].set_ylim([0, 70])
axs[0].set_xlim([0, 80])
axs[0].set_yticks([26, 57])
axs[0].text(0.02, 0.97, 'A', transform=axs[0].transAxes, fontsize=text_size, fontweight='bold', va='top', ha='left')

axs[1].plot(lahiri1982_fig5_hyper['time'], lahiri1982_fig5_hyper['fr'],
            linestyle='None', color='grey', marker='o', markersize=o_marker_size,
            label='Lahiri et al. (1982)')
axs[1].plot(time_yama, yama_fr_26, label='Yamamoto et al. (1979)', linestyle=yama_line, color='black')
axs[1].plot(time_cut, ursino2000_fr_hyper_cut, label='Ursino et al. (2000)', linestyle='-', color='black')
axs[1].plot(time_cut, magosso2001_fr_hyper_cut, label='Magosso et al. (2001)', linestyle='--', color='black')
axs[1].plot(time_cut, ursino2002_fr_hyper_cut, label='Ursino et al. (2002)', linestyle='-.', color='black')
axs[1].plot(time_cut, virkki2007_fr_hyper_cut, label='Virkki et al. (2007)', linestyle=':', color='black')
axs[1].set_ylabel('Firing rate (s$^{-1}$)', size=label_size)
axs[1].legend(frameon=True, fontsize=legend_fontsize)
axs[1].text(0.02, 0.97, 'B', transform=axs[1].transAxes, fontsize=text_size, fontweight='bold', va='top', ha='left')
axs[1].text(0.3, 0.97, 'PaO$_2$ 400 mmHg', transform=axs[1].transAxes, fontsize=text_size, va='top', ha='left')
axs[1].set_ylim(-1, 35)

axs[2].plot(lahiri1982_fig5_hypo['time'], lahiri1982_fig5_hypo['fr'],
            linestyle='None', color='grey', marker='o', markersize=o_marker_size,
            label='Lahiri et al. (1982)')
axs[2].plot(time_yama, yama_fr_26, label='Yamamoto et al. (1979)', linestyle=yama_line, color='black')
axs[2].plot(time_cut, ursino2000_fr_hypo_cut, label='Ursino et al. (2000)', linestyle='-', color='black')
axs[2].plot(time_cut, magosso2001_fr_hypo_cut, label='Magosso et al. (2001)', linestyle='--', color='black')
axs[2].plot(time_cut, ursino2002_fr_hypo_cut, label='Ursino et al. (2002)', linestyle='-.', color='black')
axs[2].plot(time_cut, virkki2007_fr_hypo_cut, label='Virkki et al. (2007)', linestyle=':', color='black')
axs[2].set_xlabel('Time (s)', size=label_size)
axs[2].set_ylabel('Firing rate (s$^{-1}$)', size=label_size)
axs[2].legend(frameon=True, fontsize=legend_fontsize)
axs[2].text(0.02, 0.97, 'C', transform=axs[2].transAxes, fontsize=text_size, fontweight='bold', va='top', ha='left')
axs[2].text(0.3, 0.97, 'PaO$_2$ 44 mmHg', transform=axs[2].transAxes, fontsize=text_size, va='top', ha='left')
axs[2].set_ylim(-1, 35)

plt.tight_layout()
plt.savefig(os.path.join(output_file_path, 'PaCO2_dyn_fr_26_57_26.png'), dpi=300)


# Dynamic PaCO2 repeated step: 40 → 120 → 40 → 120 mmHg (Black et al., 1971, Fig. 3b)
start_time = 0
end_time = 140
interval = 0.01

time, ursino2000_fr, magosso2001_fr, ursino2002_fr, virkki2007_fr = opencor_mod(
    cellml_path, start_time, end_time, interval,
    dyn=dyn_40_120_40_120_hyperox, tau_zh_val=tau_zh_val_adj
)
time_yama, _, _, _, yama_fr_repeat = yama_mod(T=[10, 30, 16, 34], CO2=[0, 0.3, 0, 0.3])

cutoff_index = np.searchsorted(time, 50)
time_cut = time[cutoff_index:] - 50

ursino2000_fr_cut = ursino2000_fr[cutoff_index:]
magosso2001_fr_cut = magosso2001_fr[cutoff_index:]
ursino2002_fr_cut = ursino2002_fr[cutoff_index:]
virkki2007_fr_cut = virkki2007_fr[cutoff_index:]

PaCO2_times = [0, 10, 40, 50, 90]
PaCO2_values_dyn = [40, 40, 120, 40, 120]

fig, axs = plt.subplots(2, 1, figsize=(8, 8), sharex=True, gridspec_kw={'height_ratios': [0.5, 1.5]})

axs[0].step(PaCO2_times, PaCO2_values_dyn, linestyle='-', color='black')
axs[0].set_ylabel('PaCO$_2$\n(mmHg)', size=label_size)
axs[0].set_ylim([0, 130])
axs[0].set_xlim([0, 90])
axs[0].set_yticks([40, 120])
axs[0].text(0.02, 0.97, 'A', transform=axs[0].transAxes, fontsize=text_size, fontweight='bold', va='top', ha='left')

axs[1].plot(black1971_fig3b_data['time'], black1971_fig3b_data['fr'],
            linestyle='None', color='grey', marker='o', markersize=o_marker_size,
            label='Black et al. (1971)')
axs[1].plot(time_yama, yama_fr_repeat, label='Yamamoto et al. (1979)', linestyle=yama_line, color='black')
axs[1].plot(time_cut, ursino2000_fr_cut, label='Ursino et al. (2000)', linestyle='-', color='black')
axs[1].plot(time_cut, magosso2001_fr_cut, label='Magosso et al. (2001)', linestyle='--', color='black')
axs[1].plot(time_cut, ursino2002_fr_cut, label='Ursino et al. (2002)', linestyle='-.', color='black')
axs[1].plot(time_cut, virkki2007_fr_cut, label='Virkki et al. (2007)', linestyle=':', color='black')
axs[1].set_ylabel('Firing rate (s$^{-1}$)', size=label_size)
axs[1].legend(frameon=True, fontsize=legend_fontsize, loc='upper left', bbox_to_anchor=(0.2, 1))
axs[1].text(0.02, 0.97, 'B', transform=axs[1].transAxes, fontsize=text_size, fontweight='bold', va='top', ha='left')
axs[1].set_ylim(-1, 27)

plt.tight_layout()
plt.savefig(os.path.join(output_file_path, 'PaCO2_dyn_fr_40_120_repeat.png'), dpi=300)


# Dynamic simultaneous PaCO2 and PaO2 step change (Black et al., 1971, Fig. 5a)
start_time = 0
end_time = 190
interval = 0.01

time, ursino2000_fr, magosso2001_fr, ursino2002_fr, virkki2007_fr = opencor_mod(
    cellml_path, start_time, end_time, interval,
    dyn=dyn_PaCO2_PaO2_sim, tau_zh_val=tau_zh_val_adj
)
# Added 50 s onto first exposure to ensure steady-state is reached before the step
time_yama, _, _, _, yama_fr_sim = yama_mod(T=[67, 37, 36], CO2=[0.3, 0, 0.3])
cutoff = np.searchsorted(time_yama, 50)
time_yama_cut = time_yama[cutoff:] - 50
yama_fr_sim_cut = yama_fr_sim[cutoff:]

cutoff_index = np.searchsorted(time, 100)
time_cut = time[cutoff_index:] - 100

ursino2000_fr_cut = ursino2000_fr[cutoff_index:]
magosso2001_fr_cut = magosso2001_fr[cutoff_index:]
ursino2002_fr_cut = ursino2002_fr[cutoff_index:]
virkki2007_fr_cut = virkki2007_fr[cutoff_index:]

PaCO2_times = [0, 17, 54, 90]
PaCO2_values_dyn = [120, 120, 40, 120]

PaO2_times = [0, 17, 54, 90]
PaO2_values_dyn = [120, 120, 50, 120]

fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True, gridspec_kw={'height_ratios': [0.5, 0.5, 1.5]})

axs[0].step(PaCO2_times, PaCO2_values_dyn, linestyle='-', color='black')
axs[0].set_ylabel('PaCO$_2$\n(mmHg)', size=label_size)
axs[0].set_ylim([0, 150])
axs[0].set_xlim([0, 90])
axs[0].set_yticks([40, 120])
axs[0].text(0.02, 0.97, 'A', transform=axs[0].transAxes, fontsize=text_size, fontweight='bold', va='top', ha='left')

axs[1].step(PaO2_times, PaO2_values_dyn, linestyle='-', color='black')
axs[1].set_ylabel('PaO$_2$\n(mmHg)', size=label_size)
axs[1].set_ylim([0, 150])
axs[1].set_xlim([0, 90])
axs[1].set_yticks([50, 120])
axs[1].text(0.02, 0.97, 'B', transform=axs[1].transAxes, fontsize=text_size, fontweight='bold', va='top', ha='left')

axs[2].plot(black1971_fig5a_data['time'], black1971_fig5a_data['fr'],
            linestyle='None', color='grey', marker='o', markersize=o_marker_size,
            label='Black et al. (1971)')
axs[2].plot(time_yama_cut, yama_fr_sim_cut, label='Yamamoto et al. (1979)', linestyle=yama_line, color='black')
axs[2].plot(time_cut, ursino2000_fr_cut, label='Ursino et al. (2000)', linestyle='-', color='black')
axs[2].plot(time_cut, magosso2001_fr_cut, label='Magosso et al. (2001)', linestyle='--', color='black')
axs[2].plot(time_cut, ursino2002_fr_cut, label='Ursino et al. (2002)', linestyle='-.', color='black')
axs[2].plot(time_cut, virkki2007_fr_cut, label='Virkki et al. (2007)', linestyle=':', color='black')
axs[2].set_ylabel('Firing rate (s$^{-1}$)', size=label_size)
axs[2].legend(frameon=True, fontsize=legend_fontsize, loc='upper left', bbox_to_anchor=(0.05, 1))
axs[2].text(0.02, 0.97, 'C', transform=axs[2].transAxes, fontsize=text_size, fontweight='bold', va='top', ha='left')
axs[2].set_ylim(-1, 27)

plt.tight_layout()
plt.savefig(os.path.join(output_file_path, 'PaCO2_dyn_fr_PaCO2_PaO2_sim.png'), dpi=300)


# Steady-state firing rate vs blood flow (Virkki 2007)
start_time = 0
end_time = 60
interval = 0.01

ursino2000_all = []
magosso2001_all = []
ursino2002_all = []
virkki2007_all = []

for flow in flow_levels:
    time, ursino2000_fr, magosso2001_fr, ursino2002_fr, virkki2007_fr = opencor_mod(
        cellml_path, start_time, end_time, interval, flow=flow
    )
    ursino2000_all.append(ursino2000_fr[-1])
    magosso2001_all.append(magosso2001_fr[-1])
    ursino2002_all.append(ursino2002_fr[-1])
    virkki2007_all.append(virkki2007_fr[-1])

flow_levels_Ls = np.array(flow_levels) * 1000

plt.figure(figsize=(6, 5))
ax = plt.gca()
plt.plot(flow_levels_Ls, ursino2000_all, '-', color='black', label='Ursino et al. (2000)')
plt.plot(flow_levels_Ls, magosso2001_all, '--', color='black', label='Magosso et al. (2001)')
plt.plot(flow_levels_Ls, ursino2002_all, '-.', color='black', label='Ursino et al. (2002)')
plt.plot(flow_levels_Ls, virkki2007_all, ':', color='black', label='Virkki et al. (2007)')
plt.xlabel(r'Blood flow (L$\cdot$s$^{-1}$)', fontsize=label_size)
plt.ylabel('Steady-state firing rate (s$^{-1}$)', size=label_size)
plt.legend(frameon=True, fontsize=legend_fontsize)
plt.text(
    0.08, 0.05, 'PaO$_2$ 100 mmHg and PaCO$_2$ 40 mmHg',
    transform=ax.transAxes,
    fontsize=text_size,
    va='bottom',
    ha='left'
)
plt.ylim(-2, 15)
plt.tight_layout()
plt.savefig(os.path.join(output_file_path, 'flow_ss_fr.png'), dpi=300)
