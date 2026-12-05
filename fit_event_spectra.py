#%% Import necessary libraries
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.optimize import curve_fit
from scipy.stats import chi2
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, LogFormatterMathtext
from matplotlib.patches import Patch
from scipy.stats import wilcoxon, mannwhitneyu, spearmanr, binomtest, kruskal

FONT_SIZE = 22
plt.rcParams.update({
    'font.size': FONT_SIZE,
    'axes.titlesize': FONT_SIZE + 2,
    'axes.labelsize': FONT_SIZE,
    'xtick.labelsize': FONT_SIZE,
    'ytick.labelsize': FONT_SIZE,
    'legend.fontsize': FONT_SIZE,
    'figure.titlesize': FONT_SIZE + 4,
    'legend.markerscale': 1.0
})

BASE_DIR = Path(r"C:\Users\Will\Box\SEP_Box\SGPS_data")

# Import event peak data
df_event_peaks = pd.read_parquet(BASE_DIR / "SEP_event_peaks_summary.parquet")

# Import updated SEP event catalog
catalog_path = Path(r"C:\Users\Will\Box\SEP_Box\SGPS_data\updated_sep_catalog.csv")
sep_catalog = pd.read_csv(catalog_path, encoding='utf-8-sig')
sep_catalog.columns = sep_catalog.columns.str.strip()

# Ensure Begin_Time_UTC is UTC-aware and create the matching folder key
sep_catalog['Begin_Time_UTC'] = pd.to_datetime(sep_catalog['Begin_Time_UTC'], utc=True)
sep_catalog['Event_Folder'] = 'Event_' + sep_catalog['Begin_Time_UTC'].dt.strftime('%Y%m%d_%H%M')

# Locate the '>10 MeV Maximum (pfu)' column regardless of trailing arrow characters
pfu_matches = [c for c in sep_catalog.columns if '10 MeV Maximum' in c and 'pfu' in c.lower()]
if not pfu_matches:
    raise KeyError(f"PFU column not found. Available columns: {list(sep_catalog.columns)}")

raw_pfu_col = pfu_matches[0]
sep_catalog['Max_PFU_10MeV'] = pd.to_numeric(
    sep_catalog[raw_pfu_col].astype(str).str.replace(',', '', regex=False).str.strip(),
    errors='coerce'
)

# Define S-scale
def classify_s_scale(pfu):
    """Classifies the event into the NOAA Solar Radiation Storm Scale based on peak >10 MeV pfu."""
    if pd.isna(pfu):
        return "Unknown"
    if pfu >= 100000:
        return "S5"
    elif pfu >= 10000:
        return "S4"
    elif pfu >= 1000:
        return "S3"
    elif pfu >= 100:
        return "S2"
    elif pfu >= 10:
        return "S1"
    return "Below S1"

# Fast O(1) lookup from Event_Folder -> Max_PFU_10MeV
pfu_lookup = (
    sep_catalog.drop_duplicates(subset='Event_Folder')
    .set_index('Event_Folder')['Max_PFU_10MeV']
    .to_dict()
)

#%% Create Fitting Functions
# Create Ellison & Ramaty fit
# Original formulation: https://scixplorer.org/abs/1985ApJ...298..400E/abstract?fromADS=true&ads_compat=1
# GLE Study: https://link.springer.com/article/10.1007/s11214-012-9884-2
# Usage for SEPEM peak spectra: https://www.swsc-journal.org/articles/swsc/full_html/2020/01/swsc190050/swsc190050.html

# =============================================================================
#    Ellison & Ramaty (1985): j(E) = j0 * E^(-gamma) * exp(-E / E0)
# =============================================================================
def ellison_ramaty_log10(E, log10_j0, gamma, E0):
    """Returns log10(Flux) for the Ellison & Ramaty model."""
    E = np.asarray(E, dtype=float)
    return log10_j0 - gamma * np.log10(E) - (E / E0) * np.log10(np.e)

def ellison_ramaty(E, log10_j0, gamma, E0):
    """Returns linear Flux for the Ellison & Ramaty model."""
    return 10.0 ** ellison_ramaty_log10(E, log10_j0, gamma, E0)

# Create Wang & Guo Spectral Fit
# Wang-Guo (2024) Modified Power-Law Model (4 parameters: k = 4)
def wang_guo_log10(E, log10_j0, gamma, E_c, alpha):
    """
    Log10 differential peak flux for the Wang-Guo (2024) modified power-law:
        j(E) = j0 * (E^alpha + E_c^alpha)^(-gamma / alpha)
    where E_c^alpha = (4/9) * (V_sw / kappa_0) * r.

    Parameters:
        log10_j0 : log10 normalization constant
        gamma    : high-energy power-law index (> 0)
        E_c      : characteristic rollover/cooling energy in MeV (> 0)
        alpha    : diffusion energy-dependence exponent (> 0)
    """
    E = np.asarray(E, dtype=float)
    log_sum = np.logaddexp(alpha * np.log(E), alpha * np.log(E_c)) / np.log(10.0)
    return log10_j0 - (gamma / alpha) * log_sum

# Create Band Function Fit
# Original formulation: https://scixplorer.org/abs/1993ApJ...413..281B/abstract?fromADS=true&ads_compat=1
# SEPEM Study https://www.aanda.org/articles/aa/full_html/2024/11/aa50046-24/aa50046-24.html
# =============================================================================
#    Band (1993) Double Power Law
#    Uses delta_gamma = (gamma_b - gamma_a) > 0 to guarantee gamma_b > gamma_a
# =============================================================================
def band_log10(E, log10_j0, gamma_a, delta_gamma, E0):
    """
    Returns log10(Flux) for the Band function.
    Parameters:
        log10_j0    : log10 normalization constant
        gamma_a     : low-energy spectral index
        delta_gamma : gamma_b - gamma_a (must be > 0 so high-energy slope is steeper)
        E0          : rollover energy (MeV); break energy is E_b = delta_gamma * E0
    """
    E = np.asarray(E, dtype=float)
    gamma_b = gamma_a + delta_gamma
    E_break = delta_gamma * E0

    low_E = log10_j0 - gamma_a * np.log10(E) - (E / E0) * np.log10(np.e)
    high_E = (log10_j0 - gamma_b * np.log10(E) + delta_gamma * np.log10(E_break) - delta_gamma * np.log10(np.e))

    return np.where(E < E_break, low_E, high_E)

def band(E, log10_j0, gamma_a, delta_gamma, E0):
    """Returns linear Flux for the Band function."""
    return 10.0 ** band_log10(E, log10_j0, gamma_a, delta_gamma, E0)


#%% Fit Absolute Max Spectra (Weighted Chi-Squared GOF + Scale-Invariant AICc/BIC)
def compute_chi2_gof(residuals, sigma, k):
    """Returns (chi2_val, chi2_red, p_value) for weighted residuals."""
    n = len(residuals)
    dof = n - k
    if dof <= 0 or np.any(sigma <= 0):
        return np.nan, np.nan, np.nan
    chi2_val = np.sum((residuals / sigma) ** 2)
    chi2_red = chi2_val / dof
    p_val = chi2.sf(chi2_val, dof)
    return chi2_val, chi2_red, p_val

def compute_bic_scale_invariant(chi2_val, n, k):
    """Scale-invariant weighted BIC: n*ln(chi2/n) + k*ln(n)."""
    if pd.isna(chi2_val) or chi2_val <= 0 or n <= k:
        return np.nan
    return n * np.log(chi2_val / n) + k * np.log(n)

def compute_aicc_scale_invariant(chi2_val, n, k):
    """Scale-invariant weighted AICc: n*ln(chi2/n) + 2k + 2k(k+1)/(n-k-1)."""
    if pd.isna(chi2_val) or chi2_val <= 0 or n <= k + 1:
        return np.nan
    aic = n * np.log(chi2_val / n) + 2 * k
    return aic + (2 * k * (k + 1)) / (n - k - 1)

def pick_best_model(scores_dict):
    """Returns model name with the lowest valid (non-NaN) IC score, or None."""
    valid = {k: v for k, v in scores_dict.items() if pd.notna(v)}
    return min(valid, key=valid.get) if valid else None


# --- Mode Toggle ---
GROUP_BY_ORIENTATION_ONLY = True  # True = 2 spectra/event (East & West pooled); False = per (Sat, Orientation)
mode_tag = "grouped_EW" if GROUP_BY_ORIENTATION_ONLY else "per_sensor"

fit_records = []
peak_type, uncert_col = 'TotalMaxFlux', 'TotalMaxUncert'

group_cols = ['Event', 'Orientation'] if GROUP_BY_ORIENTATION_ONLY else ['Event', 'Satellite', 'Orientation']

for group_key, df_group in df_event_peaks.groupby(group_cols):
    if GROUP_BY_ORIENTATION_ONLY:
        event_name, orientation = group_key
        sat = 'ALL'
    else:
        event_name, sat, orientation = group_key

    event_pfu = pfu_lookup.get(event_name, np.nan)
    event_s_scale = classify_s_scale(event_pfu)

    # Exclude background channels so flat noise floors don't skew the high-energy tail
    df_real = df_group[~df_group['IsBackground'].fillna(False)].sort_values('EffectiveEnergy')

    df_valid = df_real.dropna(subset=['EffectiveEnergy', peak_type, uncert_col])
    df_valid = df_valid[
        (df_valid['EffectiveEnergy'] > 0) &
        (df_valid[peak_type] > 0) &
        (df_valid[uncert_col] > 0)
    ]

    E = df_valid['EffectiveEnergy'].to_numpy(dtype=float)
    flux = df_valid[peak_type].to_numpy(dtype=float)
    uncert = df_valid[uncert_col].to_numpy(dtype=float)
    n_pts = len(E)

    row = {
        'Event': event_name,
        'Satellite': sat,
        'Orientation': orientation,
        'Max_PFU_10MeV': event_pfu,
        'S_Scale': event_s_scale,
        'PeakType': peak_type,
        'N_Points': n_pts,
        # Ellison & Ramaty (k=3)
        'ER_log10_j0': np.nan, 'ER_gamma': np.nan, 'ER_E0': np.nan,
        'ER_rmse': np.nan, 'ER_chi2': np.nan, 'ER_chi2_red': np.nan, 'ER_pval': np.nan,
        'ER_bic': np.nan, 'ER_aicc': np.nan,
        # Band (k=4)
        'Band_log10_j0': np.nan, 'Band_gamma_a': np.nan, 'Band_gamma_b': np.nan,
        'Band_E0': np.nan, 'Band_E_break': np.nan,
        'Band_rmse': np.nan, 'Band_chi2': np.nan, 'Band_chi2_red': np.nan, 'Band_pval': np.nan,
        'Band_bic': np.nan, 'Band_aicc': np.nan,
        # Wang & Guo (k=4)
        'WG_log10_j0': np.nan, 'WG_gamma': np.nan, 'WG_Ec': np.nan, 'WG_alpha': np.nan,
        'WG_rmse': np.nan, 'WG_chi2': np.nan, 'WG_chi2_red': np.nan, 'WG_pval': np.nan,
        'WG_bic': np.nan, 'WG_aicc': np.nan,
        # Model comparison
        'BestModel_BIC': None, 'BestModel_AICc': None,
    }

    if n_pts < 4:
        fit_records.append(row)
        continue

    log_flux = np.log10(flux)
    sigma_log = uncert / (flux * np.log(10.0))

    # 1. Fit Ellison & Ramaty (k=3 -> needs >= 4 points)
    try:
        p0_er = [log_flux[0], 2.0, 30.0]
        bounds_er = ([-10.0, 0.0, 0.5], [15.0, 10.0, 2000.0])
        popt_er, _ = curve_fit(
            ellison_ramaty_log10, E, log_flux,
            sigma=sigma_log, absolute_sigma=True,
            p0=p0_er, bounds=bounds_er, maxfev=10000
        )
        resid_er = log_flux - ellison_ramaty_log10(E, *popt_er)
        er_chi2, er_chi2_red, er_pval = compute_chi2_gof(resid_er, sigma_log, k=3)

        row['ER_log10_j0'], row['ER_gamma'], row['ER_E0'] = popt_er
        row['ER_rmse'] = np.sqrt(np.mean(resid_er ** 2))
        row['ER_chi2'] = er_chi2
        row['ER_chi2_red'] = er_chi2_red
        row['ER_pval'] = er_pval
        row['ER_bic'] = compute_bic_scale_invariant(er_chi2, n_pts, k=3)
        row['ER_aicc'] = compute_aicc_scale_invariant(er_chi2, n_pts, k=3)
    except RuntimeError:
        pass

    # 2. Fit Band (k=4 -> needs >= 5 points)
    if n_pts >= 5:
        try:
            p0_band = [log_flux[0], 1.5, 2.0, 30.0]
            bounds_band = ([-10.0, 0.0, 0.05, 0.5], [15.0, 8.0, 12.0, 2000.0])
            popt_b, _ = curve_fit(
                band_log10, E, log_flux,
                sigma=sigma_log, absolute_sigma=True,
                p0=p0_band, bounds=bounds_band, maxfev=20000
            )
            resid_b = log_flux - band_log10(E, *popt_b)
            band_chi2, band_chi2_red, band_pval = compute_chi2_gof(resid_b, sigma_log, k=4)
            log10_j0, gamma_a, delta_gamma, E0 = popt_b

            row['Band_log10_j0'] = log10_j0
            row['Band_gamma_a'] = gamma_a
            row['Band_gamma_b'] = gamma_a + delta_gamma
            row['Band_E0'] = E0
            row['Band_E_break'] = delta_gamma * E0
            row['Band_rmse'] = np.sqrt(np.mean(resid_b ** 2))
            row['Band_chi2'] = band_chi2
            row['Band_chi2_red'] = band_chi2_red
            row['Band_pval'] = band_pval
            row['Band_bic'] = compute_bic_scale_invariant(band_chi2, n_pts, k=4)
            row['Band_aicc'] = compute_aicc_scale_invariant(band_chi2, n_pts, k=4)
        except RuntimeError:
            pass

        # 3. Fit Wang & Guo (k=4 -> needs >= 5 points)
        try:
            p0_wg = [log_flux[0], 3.0, 15.0, 1.0]
            bounds_wg = ([-10.0, 0.5, 0.1, 0.1], [15.0, 12.0, 500.0, 10.0])
            popt_wg, _ = curve_fit(
                wang_guo_log10, E, log_flux,
                sigma=sigma_log, absolute_sigma=True,
                p0=p0_wg, bounds=bounds_wg, maxfev=20000
            )
            resid_wg = log_flux - wang_guo_log10(E, *popt_wg)
            wg_chi2, wg_chi2_red, wg_pval = compute_chi2_gof(resid_wg, sigma_log, k=4)

            row['WG_log10_j0'], row['WG_gamma'], row['WG_Ec'], row['WG_alpha'] = popt_wg
            row['WG_rmse'] = np.sqrt(np.mean(resid_wg ** 2))
            row['WG_chi2'] = wg_chi2
            row['WG_chi2_red'] = wg_chi2_red
            row['WG_pval'] = wg_pval
            row['WG_bic'] = compute_bic_scale_invariant(wg_chi2, n_pts, k=4)
            row['WG_aicc'] = compute_aicc_scale_invariant(wg_chi2, n_pts, k=4)
        except RuntimeError:
            pass

    # 4. Select Best Model by lower BIC and AICc
    row['BestModel_BIC'] = pick_best_model({
        'EllisonRamaty': row['ER_bic'],
        'Band':          row['Band_bic'],
        'WangGuo':       row['WG_bic'],
    })
    row['BestModel_AICc'] = pick_best_model({
        'EllisonRamaty': row['ER_aicc'],
        'Band':          row['Band_aicc'],
        'WangGuo':       row['WG_aicc'],
    })

    fit_records.append(row)

# Convert to DataFrame and save
df_fits = pd.DataFrame(fit_records)
df_fits.to_parquet(BASE_DIR / f"SEP_spectral_fits_{mode_tag}.parquet", index=False)
df_fits.to_csv(BASE_DIR / f"SEP_spectral_fits_{mode_tag}.csv", index=False)

# Summary Table: Spectral Fit Performance Grouped by East & West
def fmt_pct_good(p_series):
    """Returns formatted 'XX.X% (good/total)' for p >= 0.05."""
    valid = p_series.dropna()
    if valid.empty:
        return "N/A"
    n_good = int((valid >= 0.05).sum())
    return f"{n_good / len(valid):.1%} ({n_good}/{len(valid)})"


def summarize_fits(df_sub, sel_col='BestModel_AICc'):
    n_total = len(df_sub)

    df_er_sel = df_sub[df_sub[sel_col] == 'EllisonRamaty']
    df_band_sel = df_sub[df_sub[sel_col] == 'Band']
    df_wg_sel = df_sub[df_sub[sel_col] == 'WangGuo']

    winning_p = pd.concat([df_er_sel['ER_pval'], df_band_sel['Band_pval'], df_wg_sel['WG_pval']])

    return {
        'Total Spectra':               n_total,
        'Unique Events':               df_sub['Event'].nunique(),
        'BIC: Ellison-Ramaty':         int((df_sub['BestModel_BIC'] == 'EllisonRamaty').sum()),
        'BIC: Band':                   int((df_sub['BestModel_BIC'] == 'Band').sum()),
        'BIC: Wang-Guo':               int((df_sub['BestModel_BIC'] == 'WangGuo').sum()),
        'BIC: None/Failed':            int(df_sub['BestModel_BIC'].isna().sum()),
        'AICc: Ellison-Ramaty':        int((df_sub['BestModel_AICc'] == 'EllisonRamaty').sum()),
        'AICc: Band':                  int((df_sub['BestModel_AICc'] == 'Band').sum()),
        'AICc: Wang-Guo':              int((df_sub['BestModel_AICc'] == 'WangGuo').sum()),
        'AICc: None/Failed':           int(df_sub['BestModel_AICc'].isna().sum()),
        'ER Median chi2_red (All)':    f"{df_sub['ER_chi2_red'].median():.3f}",
        'ER p >= 0.05 (All)':          fmt_pct_good(df_sub['ER_pval']),
        'ER p >= 0.05 (Selected)':     fmt_pct_good(df_er_sel['ER_pval']),
        'Band Median chi2_red (All)':  f"{df_sub['Band_chi2_red'].median():.3f}",
        'Band p >= 0.05 (All)':        fmt_pct_good(df_sub['Band_pval']),
        'Band p >= 0.05 (Selected)':   fmt_pct_good(df_band_sel['Band_pval']),
        'WG Median chi2_red (All)':    f"{df_sub['WG_chi2_red'].median():.3f}",
        'WG p >= 0.05 (All)':          fmt_pct_good(df_sub['WG_pval']),
        'WG p >= 0.05 (Selected)':     fmt_pct_good(df_wg_sel['WG_pval']),
        'Winning Model p >= 0.05':     fmt_pct_good(winning_p),
    }

summary_cols = {}
for orient in ['East', 'West']:
    df_o = df_fits[df_fits['Orientation'] == orient]
    if not df_o.empty:
        summary_cols[orient] = summarize_fits(df_o, sel_col='BestModel_AICc')
summary_cols['All'] = summarize_fits(df_fits, sel_col='BestModel_AICc')

df_fit_summary = pd.DataFrame(summary_cols)
df_fit_summary.index.name = 'Metric'

print(f"\n{'='*75}")
print(f"Absolute Max Spectral Fit Summary (mode={mode_tag})")
print(f"{'='*75}")
print(df_fit_summary.to_string())

# Event Counts by S-Scale (unique events per orientation & overall)
s_scale_order = ['Below S1', 'S1', 'S2', 'S3', 'S4', 'S5', 'Unknown']
s_scale_table = pd.DataFrame({
    'East': df_fits[df_fits['Orientation'] == 'East'].drop_duplicates('Event')['S_Scale'].value_counts(),
    'West': df_fits[df_fits['Orientation'] == 'West'].drop_duplicates('Event')['S_Scale'].value_counts(),
    'All':  df_fits.drop_duplicates('Event')['S_Scale'].value_counts(),
}).reindex([s for s in s_scale_order if s in df_fits['S_Scale'].unique()]).fillna(0).astype(int)
s_scale_table.index.name = 'S_Scale'

print(f"\n{'='*45}")
print("Unique Event Counts by NOAA S-Scale")
print(f"{'='*45}")
print(s_scale_table.to_string())

df_fit_summary.to_csv(BASE_DIR / f"Fit_Performance_Summary_{mode_tag}.csv")
s_scale_table.to_csv(BASE_DIR / f"Event_Counts_By_S_Scale_{mode_tag}.csv")


#%% Plot ER, Band, and Wang-Guo Fit Parameter Histograms (Absolute Peak, East vs. West)
hist_dir = BASE_DIR / "Stat_Plots"
hist_dir.mkdir(parents=True, exist_ok=True)
orient_colors = {'East': '#1f77b4', 'West': '#ff7f0e'}

# Parameter specs: (column_name, x_label, is_log_axis, convert_from_log10, linear_bin_width)
er_params_hist = [
    ('ER_log10_j0', r'$j_0$',       True,  True,  None),
    ('ER_gamma',    r'$\gamma$',    False, False, 0.25),
    ('ER_E0',       r'$E_0$ (MeV)', True,  False, None),
]

band_params_hist = [
    ('Band_log10_j0', r'$j_0$',                      True,  True,  None),
    ('Band_gamma_a',  r'$\gamma_a$',                 False, False, 0.25),
    ('Band_gamma_b',  r'$\gamma_b$',                 False, False, 0.5),
    ('Band_E0',       r'$E_0$ (MeV)',                True,  False, None),
    ('Band_E_break',  r'$E_{\mathrm{break}}$ (MeV)', True,  False, None),
]

wg_params_hist = [
    ('WG_log10_j0', r'$j_0$',       True,  True,  None),
    ('WG_gamma',    r'$\gamma$',    False, False, 0.25),
    ('WG_Ec',       r'$E_c$ (MeV)', True,  False, None),
    ('WG_alpha',    r'$\alpha$',    False, False, 0.25),
]


def compute_bin_edges(vals, is_log, bin_width=None, bins=20, bins_per_decade=4):
    if is_log:
        log_step = 1.0 / bins_per_decade
        log_min = np.floor(np.log10(vals.min()) / log_step) * log_step
        log_max = np.ceil(np.log10(vals.max()) / log_step) * log_step
        if log_max == log_min:
            log_max = log_min + log_step
        return 10.0 ** np.arange(log_min, log_max + log_step / 2, log_step)

    if bin_width is not None:
        low = np.floor(vals.min() / bin_width) * bin_width
        high = np.ceil(vals.max() / bin_width) * bin_width
        if high == low:
            high = low + bin_width
        return np.arange(low, high + bin_width / 2, bin_width)

    vmin, vmax = vals.min(), vals.max()
    if vmin == vmax:
        vmin, vmax = vmin - 0.5, vmax + 0.5
    return np.linspace(vmin, vmax, bins + 1)


def compute_global_bins(df_full, params, bins=20, bins_per_decade=4):
    global_bins = {}
    for col, _, is_log, from_log10, bin_width in params:
        vals = df_full[col].dropna()
        if from_log10:
            vals = 10.0 ** vals
        if is_log:
            vals = vals[vals > 0]
        if vals.empty:
            continue

        global_bins[col] = compute_bin_edges(
            vals, is_log=is_log, bin_width=bin_width,
            bins=bins, bins_per_decade=bins_per_decade
        )
    return global_bins


def plot_param_histograms(
    df_sub, params, model_name, save_path,
    title_suffix="", bins=20, bins_per_decade=4, y_pad=1.25, global_bins=None
):
    n_params = len(params)
    ncols = 3
    nrows = int(np.ceil(n_params / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 6.0 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (col, xlabel, is_log, from_log10, bin_width) in zip(axes, params):
        vals_east = df_sub.loc[df_sub['Orientation'] == 'East', col].dropna()
        vals_west = df_sub.loc[df_sub['Orientation'] == 'West', col].dropna()

        if from_log10:
            vals_east = 10.0 ** vals_east
            vals_west = 10.0 ** vals_west

        if is_log:
            vals_east = vals_east[vals_east > 0]
            vals_west = vals_west[vals_west > 0]

        combined = pd.concat([vals_east, vals_west])
        if combined.empty:
            ax.set_title(f"{xlabel} (No Data)")
            continue

        if global_bins is not None and col in global_bins:
            bin_edges = global_bins[col]
        else:
            bin_edges = compute_bin_edges(
                combined, is_log=is_log, bin_width=bin_width,
                bins=bins, bins_per_decade=bins_per_decade
            )

        if is_log:
            ax.set_xscale('log')
            ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
            ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10.0))

        for orient, vals in [('East', vals_east), ('West', vals_west)]:
            if vals.empty:
                continue
            color = orient_colors[orient]
            med = vals.median()
            med_str = f"{med:.2e}" if from_log10 else f"{med:.2f}"

            ax.hist(
                vals, bins=bin_edges, alpha=0.5, color=color, edgecolor='black',
                linewidth=0.8, label=f"{orient} (n={len(vals)}, med={med_str})"
            )
            ax.axvline(med, color=color, linestyle='--', linewidth=1.8)

        ax.set_xlim(bin_edges[0], bin_edges[-1])
        _, ymax = ax.get_ylim()
        ax.set_ylim(0, ymax * y_pad)

        ax.set_xlabel(xlabel)
        ax.set_ylabel('Count')
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.legend(loc='upper right', fontsize=13, framealpha=0.9)

    for ax in axes[n_params:]:
        ax.set_visible(False)

    suffix_str = f" — {title_suffix}" if title_suffix else " — Absolute Peak"
    fig.suptitle(f"{model_name} Fit Parameters{suffix_str} (East vs. West)", y=1.01)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


plot_param_histograms(
    df_fits, er_params_hist, 'Ellison-Ramaty',
    hist_dir / f"ER_Parameters_TotalMaxFlux_Hist_{mode_tag}.png"
)
plot_param_histograms(
    df_fits, band_params_hist, 'Band',
    hist_dir / f"Band_Parameters_TotalMaxFlux_Hist_{mode_tag}.png"
)
plot_param_histograms(
    df_fits, wg_params_hist, 'Wang-Guo',
    hist_dir / f"WG_Parameters_TotalMaxFlux_Hist_{mode_tag}.png"
)

print(f"Saved parameter histograms to {hist_dir}")

#%% East vs. West Fit Quality Comparison (Paired Wilcoxon + Exact McNemar's Test)
ew_gof_dir = BASE_DIR / "Stat_Plots"
ew_gof_dir.mkdir(parents=True, exist_ok=True)

# Metrics to test per model: (prefix, model_name)
models_to_check = [
    ('ER',   'Ellison-Ramaty'),
    ('Band', 'Band'),
    ('WG',   'Wang-Guo'),
]

# Continuous metrics: (suffix, label, is_log_ratio)
gof_metrics = [
    ('chi2_red', r'$\chi^2_{\mathrm{red}}$', True),
    ('rmse',     'RMSE (log10 flux)',        True),
    ('pval',     r'$\chi^2$ $p$-value',      False),
]

m_tests = len(gof_metrics)  # Bonferroni per model (m=3)
ew_gof_rows = []

for prefix, model_name in models_to_check:
    for suffix, label, is_log in gof_metrics:
        col = f"{prefix}_{suffix}"
        piv = df_fits.pivot_table(
            index=['Event', 'Satellite'],
            columns='Orientation',
            values=col,
            aggfunc='first'
        )

        if {'East', 'West'}.issubset(piv.columns):
            paired = piv[['East', 'West']].dropna()
            if is_log:
                paired = paired[(paired['East'] > 0) & (paired['West'] > 0)]
        else:
            paired = pd.DataFrame(columns=['East', 'West'])

        n_pairs = len(paired)
        wilcoxon_p = np.nan
        med_delta = np.nan
        pct_east_better = np.nan

        if n_pairs >= 5:
            if is_log:
                diff = np.log10(paired['West'] / paired['East'])
                med_delta = (paired['West'] / paired['East']).median()
                # Lower chi2_red / rmse = better fit
                pct_east_better = (paired['East'] < paired['West']).mean() * 100.0
            else:
                diff = paired['West'] - paired['East']
                med_delta = diff.median()
                # Higher p-value = better fit
                pct_east_better = (paired['East'] > paired['West']).mean() * 100.0

            if not np.allclose(diff, 0):
                _, wilcoxon_p = wilcoxon(diff, alternative='two-sided')

        wilcoxon_p_bonf = min(wilcoxon_p * m_tests, 1.0) if pd.notna(wilcoxon_p) else np.nan

        ew_gof_rows.append({
            'Model':            model_name,
            'Metric':           col,
            'Scale':            'Ratio (W/E)' if is_log else 'Diff (W-E)',
            'N_Pairs':          n_pairs,
            'East_Med':         paired['East'].median() if n_pairs > 0 else np.nan,
            'West_Med':         paired['West'].median() if n_pairs > 0 else np.nan,
            'Med_W_vs_E':       med_delta,
            'Pct_East_Better':  pct_east_better,
            'Wilcoxon_p':       wilcoxon_p,
            'Wilcoxon_p_bonf':  wilcoxon_p_bonf,
            'Sig_Bonf_05':      (wilcoxon_p_bonf < 0.05) if pd.notna(wilcoxon_p_bonf) else False,
        })

df_ew_gof = pd.DataFrame(ew_gof_rows)
df_ew_gof.to_csv(ew_gof_dir / f"East_vs_West_Fit_Quality_Stats_{mode_tag}.csv", index=False)

print(f"\n{'='*125}")
print(f"East vs. West Fit Quality Comparison (Paired Wilcoxon, Bonferroni m={m_tests} per model, mode={mode_tag})")
print(f"{'='*125}")
print(df_ew_gof.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# Exact McNemar's test on paired Good Fit (p >= 0.05) pass rates
mcnemar_rows = []
for prefix, model_name in models_to_check:
    col = f"{prefix}_pval"
    piv = df_fits.pivot_table(
        index=['Event', 'Satellite'],
        columns='Orientation',
        values=col,
        aggfunc='first'
    )
    if not {'East', 'West'}.issubset(piv.columns):
        continue
    paired = piv[['East', 'West']].dropna()
    e_good = paired['East'] >= 0.05
    w_good = paired['West'] >= 0.05

    both_good = int((e_good & w_good).sum())
    east_only = int((e_good & ~w_good).sum())
    west_only = int((~e_good & w_good).sum())
    both_poor = int((~e_good & ~w_good).sum())

    n_disc = east_only + west_only
    mcnemar_p = binomtest(east_only, n_disc, 0.5, alternative='two-sided').pvalue if n_disc > 0 else np.nan

    mcnemar_rows.append({
        'Model':         model_name,
        'N_Pairs':       len(paired),
        'Both_Good':     both_good,
        'East_Only':     east_only,
        'West_Only':     west_only,
        'Both_Poor':     both_poor,
        'East_Pass_%':   e_good.mean() * 100.0,
        'West_Pass_%':   w_good.mean() * 100.0,
        'McNemar_p':     mcnemar_p,
        'Sig_05':        (mcnemar_p < 0.05) if pd.notna(mcnemar_p) else False,
    })

df_mcnemar = pd.DataFrame(mcnemar_rows)
df_mcnemar.to_csv(ew_gof_dir / f"East_vs_West_PassRate_McNemar_{mode_tag}.csv", index=False)

print(f"\n{'='*105}")
print(f"Paired Good-Fit Pass Rate (p >= 0.05): East vs. West (Exact McNemar's Test, mode={mode_tag})")
print(f"{'='*105}")
print(df_mcnemar.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

#%% Ellison-Ramaty Fit Quality Analysis: Hard vs. Soft Tails (Good vs. Poor Fits)
er_gof_dir = BASE_DIR / "Stat_Plots"
er_gof_dir.mkdir(parents=True, exist_ok=True)

SGPS_CHANNELS = ['P1', 'P2A', 'P2B', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8A', 'P8B', 'P8C', 'P9', 'P10']

# Compute the highest (last) non-background ChannelNum per spectrum
df_non_bg = df_event_peaks[~df_event_peaks['IsBackground'].fillna(False)].copy()
merge_cols = ['Event', 'Orientation'] if GROUP_BY_ORIENTATION_ONLY else ['Event', 'Satellite', 'Orientation']

df_last_ch = (
    df_non_bg.groupby(merge_cols, as_index=False)['ChannelNum']
    .max()
    .rename(columns={'ChannelNum': 'Last_NonBG_ChannelNum'})
)

df_er = (
    df_fits.dropna(subset=['ER_log10_j0', 'ER_gamma', 'ER_E0', 'ER_chi2_red', 'ER_pval'])
    .merge(df_last_ch, on=merge_cols, how='left')
    .copy()
)
df_er['ER_GoodFit'] = df_er['ER_pval'] >= 0.05

# Parameters to test: (column, display_label, is_log_axis, from_log10)
test_vars = [
    ('ER_log10_j0',           r'ER $j_0$',              True,  True),
    ('ER_gamma',              r'ER $\gamma$',           False, False),
    ('ER_E0',                 r'ER $E_0$ (MeV)',        True,  False),
    ('Max_PFU_10MeV',         r'Peak >10 MeV PFU',      True,  False),
    ('Last_NonBG_ChannelNum', r'Last Non-BG Channel',   False, False),
]

m_tests = len(test_vars)
gof_rows = []

for col, label, is_log, from_log10 in test_vars:
    sub = df_er.dropna(subset=[col]).copy()
    if is_log and not from_log10:
        sub = sub[sub[col] > 0]

    good_vals = sub.loc[sub['ER_GoodFit'], col]
    poor_vals = sub.loc[~sub['ER_GoodFit'], col]

    # 1. Binary comparison: Good (p >= 0.05) vs. Poor (p < 0.05)
    mwu_p = np.nan
    if len(good_vals) >= 3 and len(poor_vals) >= 3:
        _, mwu_p = mannwhitneyu(good_vals, poor_vals, alternative='two-sided')
    mwu_p_bonf = min(mwu_p * m_tests, 1.0) if pd.notna(mwu_p) else np.nan

    # 2. Continuous Spearman correlation vs. ER_chi2_red (higher = worse fit)
    rho_chi2, p_chi2 = spearmanr(sub[col], sub['ER_chi2_red'])
    p_chi2_bonf = min(p_chi2 * m_tests, 1.0)

    # 3. Continuous Spearman correlation vs. ER_rmse (unweighted log-flux error)
    rho_rmse, p_rmse = spearmanr(sub[col], sub['ER_rmse'])
    p_rmse_bonf = min(p_rmse * m_tests, 1.0)

    gof_rows.append({
        'Parameter':       col,
        'N_Good':          len(good_vals),
        'N_Poor':          len(poor_vals),
        'Good_Med':        good_vals.median(),
        'Poor_Med':        poor_vals.median(),
        'MWU_p':           mwu_p,
        'MWU_p_bonf':      mwu_p_bonf,
        'Sig_MWU_05':      (mwu_p_bonf < 0.05) if pd.notna(mwu_p_bonf) else False,
        'Rho_vs_Chi2Red':  rho_chi2,
        'p_Chi2_bonf':     p_chi2_bonf,
        'Sig_Chi2_05':     p_chi2_bonf < 0.05,
        'Rho_vs_RMSE':     rho_rmse,
        'p_RMSE_bonf':     p_rmse_bonf,
        'Sig_RMSE_05':     p_rmse_bonf < 0.05,
    })

df_er_gof = pd.DataFrame(gof_rows)
df_er_gof.to_csv(er_gof_dir / f"ER_Good_vs_Poor_Fit_Stats_{mode_tag}.csv", index=False)

print(f"\n{'='*125}")
print(f"Ellison-Ramaty Fit Quality vs. Spectral Parameters (Bonferroni m={m_tests}, mode={mode_tag})")
print(f"{'='*125}")
print(df_er_gof.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


# Plot: Good vs. Poor ER Fits (Boxplots) + Continuous Chi2_red Trends (Scatter)
def p_to_stars(p):
    """Convert p-value to standard significance stars."""
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""

# Global mean effective energy per ChannelNum across all satellites & events
ch_energy_map = (
    df_event_peaks.groupby('ChannelNum')['EffectiveEnergy']
    .mean()
    .to_dict()
)

fig, axes = plt.subplots(2, len(test_vars), figsize=(5.4 * len(test_vars), 11.0), layout='constrained')
rng = np.random.default_rng(42)
gof_colors = {True: '#2ca02c', False: '#d62728'}  # Green = Good, Red = Poor

for j, (col, label, is_log, from_log10) in enumerate(test_vars):
    sub = df_er.dropna(subset=[col]).copy()
    if is_log and not from_log10:
        sub = sub[sub[col] > 0]

    vals_plot = (10.0 ** sub[col]) if from_log10 else sub[col]
    stat_row = df_er_gof.loc[df_er_gof['Parameter'] == col].iloc[0]
    is_ch_col = (col == 'Last_NonBG_ChannelNum')

    # --- Top Row: Boxplot (Good vs. Poor) ---
    ax_box = axes[0, j]
    pair_max = []
    for pos, is_good in [(0, True), (1, False)]:
        v = vals_plot[sub['ER_GoodFit'] == is_good].to_numpy(dtype=float)
        if len(v) == 0:
            continue
        pair_max.append(np.max(v))
        ax_box.boxplot(
            [v], positions=[pos], widths=0.48, patch_artist=True, showfliers=False,
            boxprops=dict(facecolor=gof_colors[is_good], edgecolor='black', alpha=0.55, linewidth=1.2),
            medianprops=dict(color='black', linewidth=2.0),
            whiskerprops=dict(color='black', linewidth=1.2),
            capprops=dict(color='black', linewidth=1.2),
            zorder=3
        )
        jitter = rng.uniform(-0.10, 0.10, size=len(v))
        ax_box.scatter(
            np.full(len(v), pos) + jitter, v,
            color=gof_colors[is_good], edgecolor='black', linewidth=0.6,
            s=32, alpha=0.8, zorder=4
        )

    if is_log:
        ax_box.set_yscale('log')
        ax_box.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
        ax_box.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    elif is_ch_col:
        ch_ticks = sorted(sub[col].dropna().astype(int).unique())
        ax_box.set_yticks(ch_ticks)
        ax_box.set_yticklabels([SGPS_CHANNELS[i] for i in ch_ticks], fontsize=FONT_SIZE - 5)

    # Significance bracket if MWU Bonferroni-significant
    stars = p_to_stars(stat_row['MWU_p_bonf'])
    if stars and pair_max:
        ymin, ymax = ax_box.get_ylim()
        top = max(pair_max)
        if is_log:
            span = np.log10(ymax) - np.log10(ymin)
            yb = top * (10 ** (0.04 * span))
            yt = yb * (10 ** (0.03 * span))
            y_txt = yt * (10 ** (0.01 * span))
            ax_box.set_ylim(ymin, max(ymax, y_txt * (10 ** (0.12 * span))))
        else:
            span = ymax - ymin
            yb = top + 0.04 * span
            yt = yb + 0.03 * span
            y_txt = yt + 0.01 * span
            ax_box.set_ylim(ymin, max(ymax, y_txt + 0.12 * span))
        ax_box.plot([0, 0, 1, 1], [yb, yt, yt, yb], color='black', linewidth=1.3, zorder=5)
        ax_box.text(0.5, y_txt, stars, ha='center', va='bottom',
                    fontsize=FONT_SIZE - 3, fontweight='bold')

    # Secondary right y-axis with mean effective energy (locked to final y-limits)
    if is_ch_col:
        ax_box_r = ax_box.twinx()
        ax_box_r.set_ylim(ax_box.get_ylim())
        ax_box_r.set_yticks(ch_ticks)
        ax_box_r.set_yticklabels(
            [f"{ch_energy_map[i]:.3g}".rstrip('.') if i in ch_energy_map else "-" for i in ch_ticks],
            fontsize=FONT_SIZE - 5
        )
        ax_box_r.set_ylabel('Effective Energy (MeV)', fontweight='bold')

    ax_box.set_xticks([0, 1])
    ax_box.set_xticklabels([f"Good\n(n={int(stat_row['N_Good'])})", f"Poor\n(n={int(stat_row['N_Poor'])})"],
                           fontsize=FONT_SIZE - 4)
    ax_box.set_xlim(-0.55, 1.55)
    ax_box.set_ylabel(label, fontweight='bold')
    ax_box.grid(True, axis='y', linestyle='--', alpha=0.4)

    # --- Bottom Row: Scatter (Parameter vs. ER_chi2_red) ---
    ax_sc = axes[1, j]
    for is_good, lbl in [(False, 'Poor (p < 0.05)'), (True, 'Good (p >= 0.05)')]:
        mask = sub['ER_GoodFit'] == is_good
        ax_sc.scatter(
            vals_plot[mask], sub.loc[mask, 'ER_chi2_red'],
            color=gof_colors[is_good], edgecolor='black', linewidth=0.6,
            s=40, alpha=0.8, label=lbl, zorder=4 if is_good else 3
        )

    ax_sc.set_yscale('log')
    if is_log:
        ax_sc.set_xscale('log')
        ax_sc.xaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
        ax_sc.xaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    elif is_ch_col:
        ch_ticks = sorted(sub[col].dropna().astype(int).unique())
        ax_sc.set_xticks(ch_ticks)
        ax_sc.set_xticklabels([SGPS_CHANNELS[i] for i in ch_ticks], rotation=45, ha='right', fontsize=FONT_SIZE - 6)

        # Secondary top x-axis with mean effective energy
        ax_sc_t = ax_sc.twiny()
        ax_sc_t.set_xlim(ax_sc.get_xlim())
        ax_sc_t.set_xticks(ch_ticks)
        ax_sc_t.set_xticklabels(
            [f"{ch_energy_map[i]:.3g}" if i in ch_energy_map else "-" for i in ch_ticks],
            rotation=45, ha='left', fontsize=FONT_SIZE - 6
        )
        ax_sc_t.set_xlabel('Mean Effective Energy (MeV)', fontweight='bold', labelpad=8)

    rho_val = stat_row['Rho_vs_Chi2Red']
    sp_stars = p_to_stars(stat_row['p_Chi2_bonf'])
    ax_sc.text(
        0.04, 0.95,
        f"$\\rho$ = {rho_val:.2f} {sp_stars}",
        transform=ax_sc.transAxes, ha='left', va='top',
        fontsize=FONT_SIZE - 4, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray', alpha=0.85)
    )

    ax_sc.set_xlabel(label, fontweight='bold')
    if j == 0:
        ax_sc.set_ylabel(r'ER $\chi^2_{\mathrm{red}}$', fontweight='bold')
    ax_sc.grid(True, linestyle='--', alpha=0.4)

fig.suptitle(
    f"Ellison-Ramaty Fit Quality vs. Spectral Hardness & Intensity",
    fontweight='bold'
)
fig.supxlabel(
    f"* $p_{{\\mathrm{{adj}}}}$ < 0.05   |   ** $p_{{\\mathrm{{adj}}}}$ < 0.01   |   *** $p_{{\\mathrm{{adj}}}}$ < 0.001  (Bonferroni m={m_tests})",
    fontsize=FONT_SIZE - 5, color='dimgray'
)

save_path = er_gof_dir / f"ER_Fit_Quality_Hard_vs_Soft_{mode_tag}.png"
fig.savefig(save_path, dpi=300, bbox_inches='tight')
plt.show()
plt.close(fig)

#%% Plot All Absolute Max Energy Spectra with Fits (Color = East/West, Shape = Satellite)
PLOT_BOOL = True  # Set False to skip plotting all spectra
if PLOT_BOOL:
    PLOT_BEST_FIT_ONLY = False  # Set True to only draw the AICc-winning fit

    absolute_dir = BASE_DIR / "Event_Spectra_Fits_Plots" / f"Absolute_Peak_Spectra_{mode_tag}"
    absolute_dir.mkdir(parents=True, exist_ok=True)

    sat_markers = {
        'GOES16': 'o',
        'GOES17': 's',
        'GOES18': '^',
        'GOES19': 'D',
    }
    sat_size_offset = {
        'GOES16': 0,
        'GOES17': 0,
        'GOES18': 2.5,
        'GOES19': 0,
    }
    SGPS_CHANNELS = ['P1', 'P2A', 'P2B', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8A', 'P8B', 'P8C', 'P9', 'P10']

    fit_linestyles = {
        'ER':      '-',
        'Band':    '--',
        'WangGuo': ':',
    }

    fits_lookup = df_fits.set_index(['Event', 'Satellite', 'Orientation'])

    event_meta = (
        df_fits.drop_duplicates(subset='Event')
        .set_index('Event')[['Max_PFU_10MeV', 'S_Scale']]
        .to_dict('index')
    )

    print(f"Generating Absolute Peak energy spectra plots for {df_event_peaks['Event'].nunique()} events...")

    for event_name, df_event in df_event_peaks.groupby('Event'):
        print(f"  -> Plotting spectra for {event_name}...")

        fig, ax = plt.subplots(figsize=(20, 8))
        present_sats = sorted(df_event['Satellite'].unique())

        # A. Plot data points
        for (sat, orientation), df_group in df_event.groupby(['Satellite', 'Orientation']):
            df_group = df_group.sort_values('ChannelNum')
            color = orient_colors.get(orientation, 'black')
            marker = sat_markers.get(sat, 'o')
            ms_boost = sat_size_offset.get(sat, 0)

            is_bg = df_group['IsBackground'].fillna(False)
            df_real = df_group[~is_bg]
            df_bg = df_group[is_bg]

            if not df_bg.empty:
                ax.plot(
                    df_bg['ChannelNum'], df_bg['TotalMaxFlux'],
                    color=color, linestyle='none', marker=marker, markersize=16 + ms_boost,
                    markerfacecolor='lightgray', markeredgecolor=color, markeredgewidth=1.4,
                    alpha=0.5, zorder=5
                )

            if not df_real.empty:
                ax.plot(
                    df_real['ChannelNum'], df_real['TotalMaxFlux'],
                    color=color, linestyle='none', marker=marker, markersize=16 + ms_boost,
                    markeredgecolor='black', markeredgewidth=1.2,
                    alpha=0.85, zorder=6
                )

        # B. Overlay fits
        fit_group_cols = ['Orientation'] if GROUP_BY_ORIENTATION_ONLY else ['Satellite', 'Orientation']

        for fkey, df_fgrp in df_event.groupby(fit_group_cols):
            if GROUP_BY_ORIENTATION_ONLY:
                orientation = fkey[0] if isinstance(fkey, tuple) else fkey
                sat_key = 'ALL'
            else:
                sat_key, orientation = fkey

            fit_color = orient_colors.get(orientation, 'black')
            fit_key = (event_name, sat_key, orientation)
            df_real_f = df_fgrp[~df_fgrp['IsBackground'].fillna(False)].dropna(subset=['EffectiveEnergy'])

            if fit_key not in fits_lookup.index or df_real_f.empty:
                continue

            fit_row = fits_lookup.loc[fit_key]
            if isinstance(fit_row, pd.DataFrame):
                fit_row = fit_row.iloc[0]

            df_curve = (
                df_real_f.groupby('ChannelNum', as_index=False)['EffectiveEnergy']
                .mean()
                .sort_values('ChannelNum')
            )
            ch_pts = df_curve['ChannelNum'].to_numpy()
            E_pts = df_curve['EffectiveEnergy'].to_numpy(dtype=float)
            best_model = fit_row.get('BestModel_AICc', None)

            if pd.notna(fit_row['ER_log10_j0']):
                is_best = (best_model == 'EllisonRamaty')
                if not PLOT_BEST_FIT_ONLY or is_best:
                    er_flux = ellison_ramaty(E_pts, fit_row['ER_log10_j0'], fit_row['ER_gamma'], fit_row['ER_E0'])
                    ax.plot(
                        ch_pts, er_flux, color=fit_color, linestyle=fit_linestyles['ER'],
                        linewidth=3, #if is_best else 1.5, 
                        alpha=0.9, #if is_best else 0.35,
                        zorder=4 #if is_best else 3
                    )

            # if pd.notna(fit_row['Band_log10_j0']):
            #     is_best = (best_model == 'Band')
            #     if not PLOT_BEST_FIT_ONLY or is_best:
            #         delta_gamma = fit_row['Band_gamma_b'] - fit_row['Band_gamma_a']
            #         band_flux = band(E_pts, fit_row['Band_log10_j0'], fit_row['Band_gamma_a'], delta_gamma, fit_row['Band_E0'])
            #         ax.plot(
            #             ch_pts, band_flux, color=fit_color, linestyle=fit_linestyles['Band'],
            #             linewidth=2.6 if is_best else 1.5, alpha=0.9 if is_best else 0.35,
            #             zorder=4 if is_best else 3
            #         )

            # if pd.notna(fit_row['WG_log10_j0']):
            #     is_best = (best_model == 'WangGuo')
            #     if not PLOT_BEST_FIT_ONLY or is_best:
            #         wg_flux = wang_guo(E_pts, fit_row['WG_log10_j0'], fit_row['WG_gamma'], fit_row['WG_Ec'], fit_row['WG_alpha'])
            #         ax.plot(
            #             ch_pts, wg_flux, color=fit_color, linestyle=fit_linestyles['WangGuo'],
            #             linewidth=2.8 if is_best else 1.6, alpha=0.9 if is_best else 0.35,
            #             zorder=4 if is_best else 3
            #         )

        energy_labels = [
            f"{df_event.loc[df_event['Channel'] == ch, 'EffectiveEnergy'].mean():.3g}"
            if not df_event[df_event['Channel'] == ch].empty and 'EffectiveEnergy' in df_event.columns
            else "-"
            for ch in SGPS_CHANNELS
        ]

        ax.set_yscale('log')
        ax.set_xlim(-0.5, len(SGPS_CHANNELS) - 0.5)
        ax.set_xticks(range(len(SGPS_CHANNELS)))
        ax.set_xticklabels(energy_labels, fontweight='bold', color='black')

        for i, ch_name in enumerate(SGPS_CHANNELS):
            ax.text(i, -0.08, ch_name, transform=ax.get_xaxis_transform(),
                    ha='center', va='top', color='dimgray', fontweight='bold')

        ax.set_xlabel('Effective Energy (MeV)', fontweight='bold', labelpad=30)
        ax.set_ylabel('Proton Flux (#/cm²/s/sr/MeV)', fontweight='bold', labelpad=10)
        ax.set_title(f"Absolute (Total Max) Peak Energy Spectrum\nEvent: {event_name.replace('Event_', '')}",
                     fontweight='bold', pad=15)

        ax.grid(True, which="major", ls="--", alpha=0.4)

        handles = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor=orient_colors['East'],
                   markeredgecolor='black', markersize=16, label='East'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor=orient_colors['West'],
                   markeredgecolor='black', markersize=16, label='West'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='lightgray',
                   markeredgecolor='gray', markeredgewidth=1.4, markersize=16,
                   alpha=0.6, label='Background'),
            Line2D([0], [0], color='none', label=''),
        ]
        for sat in present_sats:
            handles.append(
                Line2D([0], [0], marker=sat_markers.get(sat, 'o'), color='w',
                       markerfacecolor='white', markeredgecolor='black',
                       markeredgewidth=1.5, markersize=16 + sat_size_offset.get(sat, 0),
                       label=sat)
            )
        handles.extend([
            Line2D([0], [0], color='none', label=''),
            Line2D([0], [0], color='black', linestyle=fit_linestyles['ER'],
                   linewidth=4, label='Ellison-Ramaty Fit'),
            # Line2D([0], [0], color='black', linestyle=fit_linestyles['Band'],
            #        linewidth=4, label='Band Fit'),
            # Line2D([0], [0], color='black', linestyle=fit_linestyles['WangGuo'],
            #        linewidth=4, label='Wang-Guo Fit'),
        ])

        ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc='upper left',
                  borderaxespad=0., title="Legend")

        meta = event_meta.get(event_name, {})
        pfu_val = meta.get('Max_PFU_10MeV', np.nan)
        s_scale = meta.get('S_Scale', 'Unknown')

        pfu_str = f"{pfu_val:,.0f} pfu" if pd.notna(pfu_val) and pfu_val >= 10 else (
            f"{pfu_val:.0f} pfu" if pd.notna(pfu_val) else "N/A"
        )
        info_text = f">10 MeV Max: {pfu_str}\nNOAA Scale: {s_scale}"

        ax.text(
            0.98, 0.96, info_text,
            transform=ax.transAxes,
            ha='right', va='top',
            fontsize=FONT_SIZE - 2, fontweight='bold',
            bbox=dict(
                boxstyle='round,pad=0.5',
                facecolor='white',
                edgecolor='gray',
                linewidth=1.2,
                alpha=0.9
            ),
            zorder=10
        )

        plt.tight_layout()
        fig.savefig(absolute_dir / f"{event_name}_Absolute_Spectrum.png", dpi=300, bbox_inches='tight')
        plt.close(fig)

    print(f"\n{'-'*50}")
    print("ALL ABSOLUTE PEAK SPECTRA PLOTS GENERATED AND SAVED SAFELY.")
    print(f"{'-'*50}")


#%% Plot All Absolute Max Energy Spectra Combined (Color = East/West, Shape = Satellite, ER Fit Only)
PLOT_ALL_COMBINED = True
PLOT_BACKGROUND = True  # Set False to hide background points completely

if PLOT_ALL_COMBINED:
    stat_dir = BASE_DIR / "Stat_Plots"
    stat_dir.mkdir(parents=True, exist_ok=True)

    sat_markers = {
        'GOES16': 'o',
        'GOES17': 's',
        'GOES18': '^',
        'GOES19': 'D',
    }
    sat_size_offset = {
        'GOES16': 0,
        'GOES17': 0,
        'GOES18': 1.5,
        'GOES19': 0,
    }
    SGPS_CHANNELS = ['P1', 'P2A', 'P2B', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8A', 'P8B', 'P8C', 'P9', 'P10']

    fits_lookup = df_fits.set_index(['Event', 'Satellite', 'Orientation'])
    present_sats = sorted(df_event_peaks['Satellite'].unique())
    n_events = df_event_peaks['Event'].nunique()

    fig, ax = plt.subplots(figsize=(20, 9))

    for event_name, df_event in df_event_peaks.groupby('Event'):
        # A. Plot data points (Color = Orientation, Shape = Satellite)
        for (sat, orientation), df_group in df_event.groupby(['Satellite', 'Orientation']):
            df_group = df_group.sort_values('ChannelNum')
            color = orient_colors.get(orientation, 'black')
            marker = sat_markers.get(sat, 'o')
            ms_boost = sat_size_offset.get(sat, 0)

            is_bg = df_group['IsBackground'].fillna(False)
            df_real = df_group[~is_bg]
            df_bg = df_group[is_bg]

            # Background: hollow gray markers pushed to the back
            if PLOT_BACKGROUND and not df_bg.empty:
                ax.plot(
                    df_bg['ChannelNum'], df_bg['TotalMaxFlux'],
                    linestyle='none', marker=marker, markersize=8 + ms_boost,
                    markerfacecolor='none', markeredgecolor='gray', markeredgewidth=1.0,
                    alpha=0.35, zorder=2
                )

            # Real signal: solid, high-opacity colored markers on top
            if not df_real.empty:
                ax.plot(
                    df_real['ChannelNum'], df_real['TotalMaxFlux'],
                    color=color, linestyle='none', marker=marker, markersize=12 + ms_boost,
                    markerfacecolor=color, markeredgecolor='black', markeredgewidth=0.9,
                    alpha=0.85, zorder=6
                )

        # B. Overlay Ellison-Ramaty fits only (Color = Orientation)
        fit_group_cols = ['Orientation'] if GROUP_BY_ORIENTATION_ONLY else ['Satellite', 'Orientation']

        for fkey, df_fgrp in df_event.groupby(fit_group_cols):
            if GROUP_BY_ORIENTATION_ONLY:
                orientation = fkey[0] if isinstance(fkey, tuple) else fkey
                sat_key = 'ALL'
            else:
                sat_key, orientation = fkey

            fit_color = orient_colors.get(orientation, 'black')
            fit_key = (event_name, sat_key, orientation)
            df_real_f = df_fgrp[~df_fgrp['IsBackground'].fillna(False)].dropna(subset=['EffectiveEnergy'])

            if fit_key not in fits_lookup.index or df_real_f.empty:
                continue

            fit_row = fits_lookup.loc[fit_key]
            if isinstance(fit_row, pd.DataFrame):
                fit_row = fit_row.iloc[0]

            if pd.notna(fit_row['ER_log10_j0']):
                df_curve = (
                    df_real_f.groupby('ChannelNum', as_index=False)['EffectiveEnergy']
                    .mean()
                    .sort_values('ChannelNum')
                )
                ch_pts = df_curve['ChannelNum'].to_numpy()
                E_pts = df_curve['EffectiveEnergy'].to_numpy(dtype=float)

                er_flux = ellison_ramaty(
                    E_pts, fit_row['ER_log10_j0'], fit_row['ER_gamma'], fit_row['ER_E0']
                )
                ax.plot(
                    ch_pts, er_flux,
                    color=fit_color, linestyle='-', linewidth=2.2,
                    alpha=0.55, zorder=4
                )

    # Global mean effective energy labels across all events
    energy_labels = [
        f"{df_event_peaks.loc[df_event_peaks['Channel'] == ch, 'EffectiveEnergy'].mean():.3g}"
        if not df_event_peaks[df_event_peaks['Channel'] == ch].empty and 'EffectiveEnergy' in df_event_peaks.columns
        else "-"
        for ch in SGPS_CHANNELS
    ]

    ax.set_yscale('log')
    ax.set_xlim(-0.5, len(SGPS_CHANNELS) - 0.5)
    ax.set_xticks(range(len(SGPS_CHANNELS)))
    ax.set_xticklabels(energy_labels, color='black')

    for i, ch_name in enumerate(SGPS_CHANNELS):
        ax.text(i, -0.072, ch_name, transform=ax.get_xaxis_transform(),
                ha='center', va='top', color='dimgray')

    ax.set_xlabel('Effective Energy (MeV)', fontweight='bold', labelpad=32)
    ax.set_ylabel('Proton Flux (#/cm²/s/sr/MeV)', fontweight='bold', labelpad=10)
    ax.set_title(
        f"All Absolute (Total Max) Peak Energy Spectra — Ellison-Ramaty Fits\n"
        f"({n_events} Events)",
        fontweight='bold', pad=15
    )

    ax.grid(True, which="major", ls="--", alpha=0.4)

    # Legend: Orientation colors + Satellite markers + ER fit line
    handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=orient_colors['East'],
               markeredgecolor='black', markersize=16, label='East'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=orient_colors['West'],
               markeredgecolor='black', markersize=16, label='West'),
    ]
    if PLOT_BACKGROUND:
        handles.append(
            Line2D([0], [0], marker='o', color='w', markerfacecolor='none',
                   markeredgecolor='gray', markeredgewidth=1.4, markersize=16,
                   alpha=0.8, label='Background')
        )
    handles.append(Line2D([0], [0], color='none', label=''))

    for sat in present_sats:
        handles.append(
            Line2D([0], [0], marker=sat_markers.get(sat, 'o'), color='w',
                   markerfacecolor='white', markeredgecolor='black',
                   markeredgewidth=1.5, markersize=16 + sat_size_offset.get(sat, 0),
                   label=sat)
        )

    handles.extend([
        Line2D([0], [0], color='none', label=''),
        Line2D([0], [0], color='black', linestyle='-', linewidth=4, label='ER Fit'),
    ])

    ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc='upper left',
              borderaxespad=0.)

    plt.tight_layout()
    save_path = stat_dir / f"All_Events_Absolute_Spectra_ER_{mode_tag}.png"
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)

    print(f"Saved combined ER spectra plot to {save_path}")


#%% Plot All Absolute Max Energy Spectra Combined (Color = S-Scale, Linestyle = East/West, Shape = Satellite, ER Fit Only)
PLOT_ALL_BY_SSCALE = True
PLOT_BACKGROUND = True  # Set False to hide background points completely

if PLOT_ALL_BY_SSCALE:
    stat_dir = BASE_DIR / "Stat_Plots"
    stat_dir.mkdir(parents=True, exist_ok=True)

    s_scale_order = ['Below S1', 'S1', 'S2', 'S3', 'S4', 'S5', 'Unknown']
    s_scale_colors = {
        'Below S1': '#7f7f7f',  # Gray
        'S1':       '#1f77b4',  # Blue
        'S2':       '#2ca02c',  # Green
        'S3':       '#ff7f0e',  # Orange
        'S4':       '#d62728',  # Red
        'S5':       '#7b2cbf',  # Purple
        'Unknown':  '#bdbdbd',  # Light gray
    }
    orient_linestyles = {
        'East': '-',
        'West': '--',
    }

    sat_markers = {
        'GOES16': 'o',
        'GOES17': 's',
        'GOES18': '^',
        'GOES19': 'D',
    }
    sat_size_offset = {
        'GOES16': 0,
        'GOES17': 0,
        'GOES18': 1.5,
        'GOES19': 0,
    }
    SGPS_CHANNELS = ['P1', 'P2A', 'P2B', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8A', 'P8B', 'P8C', 'P9', 'P10']

    fits_lookup = df_fits.set_index(['Event', 'Satellite', 'Orientation'])
    event_scale_lookup = (
        df_fits.drop_duplicates(subset='Event')
        .set_index('Event')['S_Scale']
        .to_dict()
    )

    present_sats = sorted(df_event_peaks['Satellite'].unique())
    present_scales = [
        sc for sc in s_scale_order
        if sc in set(event_scale_lookup.values())
    ]
    n_events = df_event_peaks['Event'].nunique()

    # Plot lower-severity storms first so rarer S3/S4 events render on top
    scale_rank = {sc: idx for idx, sc in enumerate(s_scale_order)}
    sorted_events = sorted(
        df_event_peaks['Event'].unique(),
        key=lambda ev: scale_rank.get(event_scale_lookup.get(ev, 'Unknown'), 99)
    )

    fig, ax = plt.subplots(figsize=(20, 9))

    for event_name in sorted_events:
        df_event = df_event_peaks[df_event_peaks['Event'] == event_name]
        s_scale = event_scale_lookup.get(event_name, 'Unknown')
        color = s_scale_colors.get(s_scale, 'black')

        # A. Plot data points (Color = S-Scale, Shape = Satellite)
        for (sat, orientation), df_group in df_event.groupby(['Satellite', 'Orientation']):
            df_group = df_group.sort_values('ChannelNum')
            marker = sat_markers.get(sat, 'o')
            ms_boost = sat_size_offset.get(sat, 0)

            is_bg = df_group['IsBackground'].fillna(False)
            df_real = df_group[~is_bg]
            df_bg = df_group[is_bg]

            # Background: hollow gray markers pushed to the back
            if PLOT_BACKGROUND and not df_bg.empty:
                ax.plot(
                    df_bg['ChannelNum'], df_bg['TotalMaxFlux'],
                    linestyle='none', marker=marker, markersize=10 + ms_boost,
                    markerfacecolor='none', markeredgecolor='gray', markeredgewidth=1.0,
                    alpha=0.35, zorder=2
                )

            # Real signal: solid, high-opacity severity-colored markers on top
            if not df_real.empty:
                ax.plot(
                    df_real['ChannelNum'], df_real['TotalMaxFlux'],
                    color=color, linestyle='none', marker=marker, markersize=12 + ms_boost,
                    markerfacecolor=color, markeredgecolor='black', markeredgewidth=0.9,
                    alpha=0.85, zorder=6
                )

        # B. Overlay Ellison-Ramaty fits only (Color = S-Scale, Linestyle = Orientation)
        fit_group_cols = ['Orientation'] if GROUP_BY_ORIENTATION_ONLY else ['Satellite', 'Orientation']

        for fkey, df_fgrp in df_event.groupby(fit_group_cols):
            if GROUP_BY_ORIENTATION_ONLY:
                orientation = fkey[0] if isinstance(fkey, tuple) else fkey
                sat_key = 'ALL'
            else:
                sat_key, orientation = fkey

            fit_ls = orient_linestyles.get(orientation, '-')
            fit_key = (event_name, sat_key, orientation)
            df_real_f = df_fgrp[~df_fgrp['IsBackground'].fillna(False)].dropna(subset=['EffectiveEnergy'])

            if fit_key not in fits_lookup.index or df_real_f.empty:
                continue

            fit_row = fits_lookup.loc[fit_key]
            if isinstance(fit_row, pd.DataFrame):
                fit_row = fit_row.iloc[0]

            if pd.notna(fit_row['ER_log10_j0']):
                df_curve = (
                    df_real_f.groupby('ChannelNum', as_index=False)['EffectiveEnergy']
                    .mean()
                    .sort_values('ChannelNum')
                )
                ch_pts = df_curve['ChannelNum'].to_numpy()
                E_pts = df_curve['EffectiveEnergy'].to_numpy(dtype=float)

                er_flux = ellison_ramaty(
                    E_pts, fit_row['ER_log10_j0'], fit_row['ER_gamma'], fit_row['ER_E0']
                )
                ax.plot(
                    ch_pts, er_flux,
                    color=color, linestyle=fit_ls, linewidth=2.2,
                    alpha=0.60, zorder=4
                )

    # Global mean effective energy labels across all events
    energy_labels = [
        f"{df_event_peaks.loc[df_event_peaks['Channel'] == ch, 'EffectiveEnergy'].mean():.3g}"
        if not df_event_peaks[df_event_peaks['Channel'] == ch].empty and 'EffectiveEnergy' in df_event_peaks.columns
        else "-"
        for ch in SGPS_CHANNELS
    ]

    ax.set_yscale('log')
    ax.set_xlim(-0.5, len(SGPS_CHANNELS) - 0.5)
    ax.set_xticks(range(len(SGPS_CHANNELS)))
    ax.set_xticklabels(energy_labels, color='black')

    for i, ch_name in enumerate(SGPS_CHANNELS):
        ax.text(i, -0.072, ch_name, transform=ax.get_xaxis_transform(),
                ha='center', va='top', color='dimgray')

    ax.set_xlabel('Effective Energy (MeV)', fontweight='bold', labelpad=32)
    ax.set_ylabel('Proton Flux (#/cm²/s/sr/MeV)', fontweight='bold', labelpad=10)
    ax.set_title(
        f"All Absolute (Total Max) Peak Energy Spectra by Storm Severity — Ellison-Ramaty Fits\n"
        f"({n_events} Events)",
        fontweight='bold', pad=15
    )

    ax.grid(True, which="major", ls="--", alpha=0.4)

    # Legend: S-Scale colors + Background + Satellite markers + East/West linestyles
    handles = []
    for sc in present_scales:
        handles.append(
            Line2D([0], [0], marker='o', color='w', markerfacecolor=s_scale_colors[sc],
                   markeredgecolor='black', markersize=16, label=sc)
        )
    if PLOT_BACKGROUND:
        handles.append(
            Line2D([0], [0], marker='o', color='w', markerfacecolor='none',
                   markeredgecolor='gray', markeredgewidth=1.4, markersize=16,
                   alpha=0.8, label='Background')
        )
    handles.append(Line2D([0], [0], color='none', label=''))

    for sat in present_sats:
        handles.append(
            Line2D([0], [0], marker=sat_markers.get(sat, 'o'), color='w',
                   markerfacecolor='white', markeredgecolor='black',
                   markeredgewidth=1.5, markersize=16 + sat_size_offset.get(sat, 0),
                   label=sat)
        )

    handles.extend([
        Line2D([0], [0], color='none', label=''),
        Line2D([0], [0], color='black', linestyle=orient_linestyles['East'],
               linewidth=4, label='East (ER Fit)'),
        Line2D([0], [0], color='black', linestyle=orient_linestyles['West'],
               linewidth=4, label='West (ER Fit)'),
    ])

    ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc='upper left',
              borderaxespad=0.)

    plt.tight_layout()
    save_path = stat_dir / f"All_Events_Absolute_Spectra_ER_By_S_Scale_{mode_tag}.png"
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)

    print(f"Saved severity-colored ER spectra plot to {save_path}")

#%% 1. Parameter Covariance & Correlation Matrices (Catalog-Level)
corr_dir = BASE_DIR / "Stat_Plots"
corr_dir.mkdir(parents=True, exist_ok=True)

LABEL_MAP = {
    'ER_log10_j0':   r'$j_0$',
    'ER_gamma':      r'$\gamma$',
    'ER_E0':         '$E_0$\n(MeV)',
    'Band_log10_j0': r'$j_0$',
    'Band_gamma_a':  r'$\gamma_a$',
    'Band_gamma_b':  r'$\gamma_b$',
    'Band_E0':       '$E_0$\n(MeV)',
    'Band_E_break':  '$E_{\\mathrm{break}}$\n(MeV)',
    'WG_log10_j0':   r'$j_0$',
    'WG_gamma':      r'$\gamma$',
    'WG_Ec':         '$E_c$\n(MeV)',
    'WG_alpha':      r'$\alpha$',
}

def compute_spearman_with_p(df_sub, cols, title):
    """Compute and print Spearman rank correlation (rho) and two-sided p-value matrices."""
    df_mat = df_sub[cols].dropna()
    n = len(df_mat)
    print(f"\n{'='*65}")
    print(f"{title} — Spearman Correlation & p-values (n={n})")
    print(f"{'='*65}")
    if n < 3:
        print("Not enough valid fits to compute correlation.")
        return None, None

    res = spearmanr(df_mat.to_numpy(dtype=float))
    corr_df = pd.DataFrame(res.statistic, index=cols, columns=cols)
    pval_df = pd.DataFrame(res.pvalue, index=cols, columns=cols)

    print("\n--- Spearman rho ---")
    print(corr_df.to_string(float_format=lambda x: f"{x:8.3f}"))
    print("\n--- Two-Sided p-values ---")
    print(pval_df.to_string(float_format=lambda x: f"{x:8.4g}"))

    return corr_df, pval_df


def plot_corr_heatmap(corr_mat, pval_mat, title, save_path, figsize=(8, 7)):
    """Plot a diverging heatmap of Spearman rho annotated with significance stars."""
    if corr_mat is None or corr_mat.empty:
        return

    vals = corr_mat.to_numpy(dtype=float)
    pvals = pval_mat.to_numpy(dtype=float)
    labels = [LABEL_MAP.get(c, c) for c in corr_mat.columns]
    n = len(labels)

    m_tests = n * (n - 1) // 2
    pvals_adj = np.minimum(pvals * m_tests, 1.0)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(vals, cmap='RdBu_r', vmin=-1.0, vmax=1.0, aspect='equal')

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r'Spearman Correlation ($\rho$)', labelpad=10)
    cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=0, ha='center')
    ax.set_yticklabels(labels)

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which='minor', color='white', linestyle='-', linewidth=2)
    ax.tick_params(which='minor', bottom=False, left=False)

    for i in range(n):
        for j in range(n):
            v = vals[i, j]
            if np.isnan(v):
                continue
            stars = "" if i == j else p_to_stars(pvals_adj[i, j])
            cell_text = f"{v:.2f}\n{stars}" if stars else f"{v:.2f}"
            txt_color = 'white' if abs(v) > 0.55 else 'black'
            ax.text(
                j, i, cell_text,
                ha='center', va='center', linespacing=0.95,
                color=txt_color, fontweight='bold', fontsize=FONT_SIZE - 3
            )

    ax.set_title(title, fontweight='bold', pad=15)
    fig.text(
        0.5, 0.02,
        f"* $p_{{\\mathrm{{adj}}}}$ < 0.05   |   ** $p_{{\\mathrm{{adj}}}}$ < 0.01   |   *** $p_{{\\mathrm{{adj}}}}$ < 0.001  (Bonferroni, m={m_tests})",
        ha='center', fontsize=FONT_SIZE - 5, color='dimgray'
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)


# 1. Ellison-Ramaty
er_corr, er_pval = compute_spearman_with_p(
    df_fits,
    cols=['ER_log10_j0', 'ER_gamma', 'ER_E0'],
    title="Ellison-Ramaty Fit Parameters"
)
plot_corr_heatmap(
    er_corr, er_pval,
    title="Ellison-Ramaty Parameter Correlations",
    save_path=corr_dir / f"ER_Spearman_Correlation_Heatmap_{mode_tag}.png",
    figsize=(7.5, 6.5)
)

# 2. Band
band_corr, band_pval = compute_spearman_with_p(
    df_fits,
    cols=['Band_log10_j0', 'Band_gamma_a', 'Band_gamma_b', 'Band_E0', 'Band_E_break'],
    title="Band Fit Parameters"
)
plot_corr_heatmap(
    band_corr, band_pval,
    title="Band Parameter Correlations",
    save_path=corr_dir / f"Band_Spearman_Correlation_Heatmap_{mode_tag}.png",
    figsize=(9.5, 8.5)
)

# 3. Wang-Guo
wg_corr, wg_pval = compute_spearman_with_p(
    df_fits,
    cols=['WG_log10_j0', 'WG_gamma', 'WG_Ec', 'WG_alpha'],
    title="Wang-Guo Fit Parameters"
)
plot_corr_heatmap(
    wg_corr, wg_pval,
    title="Wang-Guo Parameter Correlations",
    save_path=corr_dir / f"WG_Spearman_Correlation_Heatmap_{mode_tag}.png",
    figsize=(8.5, 7.5)
)


#%% Shared Parameter List for Statistical Tests
ALL_PARAMS_TO_TEST = [
    ('ER_log10_j0',   'Ellison-Ramaty', False),
    ('ER_gamma',      'Ellison-Ramaty', False),
    ('ER_E0',         'Ellison-Ramaty', True),
    ('Band_log10_j0', 'Band',           False),
    ('Band_gamma_a',  'Band',           False),
    ('Band_gamma_b',  'Band',           False),
    ('Band_E0',       'Band',           True),
    ('Band_E_break',  'Band',           True),
    ('WG_log10_j0',   'Wang-Guo',       False),
    ('WG_gamma',      'Wang-Guo',       False),
    ('WG_Ec',         'Wang-Guo',       True),
    ('WG_alpha',      'Wang-Guo',       False),
]

MODEL_M = {
    m: sum(1 for _, mod, _ in ALL_PARAMS_TO_TEST if mod == m)
    for _, m, _ in ALL_PARAMS_TO_TEST
}


#%% 2. Per-Satellite East vs. West Statistical Comparison
if not GROUP_BY_ORIENTATION_ONLY:
    per_sat_rows = []

    for sat, df_sat in df_fits.groupby('Satellite'):
        for col, model, is_log in ALL_PARAMS_TO_TEST:
            m_tests = MODEL_M[model]

            piv = df_sat.pivot_table(
                index='Event',
                columns='Orientation',
                values=col,
                aggfunc='first'
            )

            if {'East', 'West'}.issubset(piv.columns):
                paired = piv[['East', 'West']].dropna()
                if is_log:
                    paired = paired[(paired['East'] > 0) & (paired['West'] > 0)]
            else:
                paired = pd.DataFrame(columns=['East', 'West'])

            n_pairs = len(paired)
            wilcoxon_p = np.nan
            med_delta = np.nan

            if n_pairs >= 5:
                if is_log:
                    diff = np.log10(paired['West'] / paired['East'])
                    med_delta = (paired['West'] / paired['East']).median()
                else:
                    diff = paired['West'] - paired['East']
                    med_delta = diff.median()

                if not np.allclose(diff, 0):
                    _, wilcoxon_p = wilcoxon(diff, alternative='two-sided')

            wilcoxon_p_bonf = min(wilcoxon_p * m_tests, 1.0) if pd.notna(wilcoxon_p) else np.nan

            east_all = df_sat.loc[df_sat['Orientation'] == 'East', col].dropna()
            west_all = df_sat.loc[df_sat['Orientation'] == 'West', col].dropna()
            if is_log:
                east_all = east_all[east_all > 0]
                west_all = west_all[west_all > 0]

            mwu_p = np.nan
            if len(east_all) >= 3 and len(west_all) >= 3:
                _, mwu_p = mannwhitneyu(east_all, west_all, alternative='two-sided')

            per_sat_rows.append({
                'Satellite': sat,
                'Model': model,
                'Parameter': col,
                'Bonf_m': m_tests,
                'Scale': 'Ratio (W/E)' if is_log else 'Diff (W-E)',
                'N_Pairs': n_pairs,
                'East_Med': paired['East'].median() if n_pairs > 0 else np.nan,
                'West_Med': paired['West'].median() if n_pairs > 0 else np.nan,
                'Med_W_vs_E': med_delta,
                'Wilcoxon_p': wilcoxon_p,
                'Wilcoxon_p_bonf': wilcoxon_p_bonf,
                'Sig_Bonf_05': (wilcoxon_p_bonf < 0.05) if pd.notna(wilcoxon_p_bonf) else False,
                'MWU_p_Unpaired': mwu_p,
            })

    df_ew_per_sat = pd.DataFrame(per_sat_rows)
    df_ew_per_sat.to_csv(corr_dir / "East_West_Parameter_Stats_Per_Satellite.csv", index=False)

    for sat, df_out in df_ew_per_sat.groupby('Satellite'):
        print(f"\n{'='*115}")
        print(f"East vs. West Stats — {sat} (Bonferroni per model: ER m={MODEL_M['Ellison-Ramaty']}, Band m={MODEL_M['Band']}, WG m={MODEL_M['Wang-Guo']})")
        print(f"{'='*115}")
        print(df_out.drop(columns=['Satellite']).to_string(index=False, float_format=lambda x: f"{x:.4g}"))


#%% Statistical Comparison: East vs. West Fit Parameters
stat_rows = []

for col, model, is_log in ALL_PARAMS_TO_TEST:
    piv = df_fits.pivot_table(
        index=['Event', 'Satellite'],
        columns='Orientation',
        values=col,
        aggfunc='first'
    )

    if {'East', 'West'}.issubset(piv.columns):
        paired = piv[['East', 'West']].dropna()
        if is_log:
            paired = paired[(paired['East'] > 0) & (paired['West'] > 0)]
    else:
        paired = pd.DataFrame(columns=['East', 'West'])

    n_pairs = len(paired)
    wilcoxon_p = np.nan
    med_delta = np.nan

    if n_pairs >= 5:
        if is_log:
            diff = np.log10(paired['West'] / paired['East'])
            med_delta = (paired['West'] / paired['East']).median()
        else:
            diff = paired['West'] - paired['East']
            med_delta = diff.median()

        if not np.allclose(diff, 0):
            _, wilcoxon_p = wilcoxon(diff, alternative='two-sided')

    east_all = df_fits.loc[df_fits['Orientation'] == 'East', col].dropna()
    west_all = df_fits.loc[df_fits['Orientation'] == 'West', col].dropna()
    if is_log:
        east_all = east_all[east_all > 0]
        west_all = west_all[west_all > 0]
    mwu_p = np.nan
    if len(east_all) >= 3 and len(west_all) >= 3:
        _, mwu_p = mannwhitneyu(east_all, west_all, alternative='two-sided')

    stat_rows.append({
        'Model': model,
        'Parameter': col,
        'Scale': 'Ratio (W/E)' if is_log else 'Diff (W-E)',
        'N_Pairs': n_pairs,
        'East_Med': paired['East'].median() if n_pairs > 0 else np.nan,
        'West_Med': paired['West'].median() if n_pairs > 0 else np.nan,
        'Med_W_vs_E': med_delta,
        'Wilcoxon_p': wilcoxon_p,
        'MWU_p_Unpaired': mwu_p,
    })

df_ew_stats = pd.DataFrame(stat_rows)
m_per_model = df_ew_stats.groupby('Model')['Wilcoxon_p'].transform('count')
df_ew_stats['Wilcoxon_p_adj'] = (df_ew_stats['Wilcoxon_p'] * m_per_model).clip(upper=1.0)
df_ew_stats['Sig_Adj_05'] = df_ew_stats['Wilcoxon_p_adj'] < 0.05

col_order = [
    'Model', 'Parameter', 'Scale', 'N_Pairs', 'East_Med', 'West_Med',
    'Med_W_vs_E', 'Wilcoxon_p', 'Wilcoxon_p_adj', 'Sig_Adj_05', 'MWU_p_Unpaired'
]
df_ew_stats = df_ew_stats[col_order]

df_ew_stats.to_csv(corr_dir / f"East_West_Parameter_Stats_{mode_tag}.csv", index=False)
print(df_ew_stats.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


#%% Plot Overall East vs. West Fit Parameter Boxplots (All Events Pooled)
box_dir = BASE_DIR / "Stat_Plots"
box_dir.mkdir(parents=True, exist_ok=True)

# Tuple format: (column_name, ylabel, is_log_axis, convert_from_log10)
er_params_box = [
    ('ER_log10_j0', r'$j_0$',       True,  True),
    ('ER_gamma',    r'$\gamma$',    False, False),
    ('ER_E0',       r'$E_0$ (MeV)', True,  False),
]

band_params_box = [
    ('Band_log10_j0', r'$j_0$',                      True,  True),
    ('Band_gamma_a',  r'$\gamma_a$',                 False, False),
    ('Band_gamma_b',  r'$\gamma_b$',                 False, False),
    ('Band_E0',       r'$E_0$ (MeV)',                True,  False),
    ('Band_E_break',  r'$E_{\mathrm{break}}$ (MeV)', True,  False),
]

wg_params_box = [
    ('WG_log10_j0', r'$j_0$',       True,  True),
    ('WG_gamma',    r'$\gamma$',    False, False),
    ('WG_Ec',       r'$E_c$ (MeV)', True,  False),
    ('WG_alpha',    r'$\alpha$',    False, False),
]


def plot_ew_overall_boxplots(df_sub, params, model_name, save_path, bonferroni=True):
    n_params = len(params)
    ncols = 3
    nrows = int(np.ceil(n_params / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 5.5 * nrows))
    axes = np.atleast_1d(axes).ravel()

    rng = np.random.default_rng(42)
    positions = {'East': 0, 'West': 1}
    box_width = 0.45
    m_tests = n_params if bonferroni else 1
    n_paired_last = 0

    for ax, (col, ylabel, is_log, from_log10) in zip(axes, params):
        pair_max_vals = []
        xtick_labels = []

        for orient in ['East', 'West']:
            vals = df_sub.loc[df_sub['Orientation'] == orient, col].dropna()
            if from_log10:
                vals = 10.0 ** vals
            if is_log:
                vals = vals[vals > 0]
            vals = vals.to_numpy(dtype=float)

            xtick_labels.append(f"{orient}")
            if len(vals) == 0:
                continue

            pair_max_vals.append(np.max(vals))
            pos = positions[orient]
            color = orient_colors[orient]

            ax.boxplot(
                [vals],
                positions=[pos],
                widths=box_width,
                patch_artist=True,
                showfliers=False,
                boxprops=dict(facecolor=color, edgecolor='black', alpha=0.55, linewidth=1.2),
                medianprops=dict(color='black', linewidth=2.0),
                whiskerprops=dict(color='black', linewidth=1.2),
                capprops=dict(color='black', linewidth=1.2),
                zorder=3
            )

            jitter = rng.uniform(-0.10, 0.10, size=len(vals))
            ax.scatter(
                np.full(len(vals), pos) + jitter,
                vals,
                color=color, edgecolor='black', linewidth=0.6,
                s=35, alpha=0.8, zorder=4
            )

        stars = ""
        piv = df_sub.pivot_table(
            index=['Event', 'Satellite'],
            columns='Orientation',
            values=col,
            aggfunc='first'
        )
        if {'East', 'West'}.issubset(piv.columns) and pair_max_vals:
            paired = piv[['East', 'West']].dropna()
            if from_log10:
                diff = paired['West'] - paired['East']
            elif is_log:
                paired = paired[(paired['East'] > 0) & (paired['West'] > 0)]
                diff = np.log10(paired['West'] / paired['East'])
            else:
                diff = paired['West'] - paired['East']

            n_paired_last = len(paired)
            if len(paired) >= 5 and not np.allclose(diff, 0):
                _, raw_p = wilcoxon(diff, alternative='two-sided')
                p_adj = min(raw_p * m_tests, 1.0)
                stars = p_to_stars(p_adj)

        if is_log:
            ax.set_yscale('log')
            ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
            ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))

        ymin, ymax = ax.get_ylim()
        if stars and pair_max_vals:
            pair_top = max(pair_max_vals)
            x1, x2 = positions['East'], positions['West']

            if is_log:
                log_span = np.log10(ymax) - np.log10(ymin)
                y_base = pair_top * (10 ** (0.04 * log_span))
                y_tip = y_base * (10 ** (0.03 * log_span))
                y_txt = y_tip * (10 ** (0.01 * log_span))
                new_ymax = max(ymax, y_txt * (10 ** (0.10 * log_span)))
            else:
                y_span = ymax - ymin
                y_base = pair_top + 0.04 * y_span
                y_tip = y_base + 0.03 * y_span
                y_txt = y_tip + 0.01 * y_span
                new_ymax = max(ymax, y_txt + 0.10 * y_span)

            ax.plot([x1, x1, x2, x2], [y_base, y_tip, y_tip, y_base],
                    color='black', linewidth=1.3, zorder=5)
            ax.text(0.5, y_txt, stars, ha='center', va='bottom',
                    fontsize=FONT_SIZE - 3, fontweight='bold', color='black', zorder=6)
            ax.set_ylim(ymin, new_ymax)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(xtick_labels, fontsize=FONT_SIZE - 3)
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis='y', linestyle='--', alpha=0.4)

    for ax in axes[n_params:]:
        ax.set_visible(False)

    fig.suptitle(
        f"{model_name} Fit Coefficients — East vs. West (All Events)",
        fontweight='bold', y=0.98
    )
    corr_note = f"Bonferroni m={n_params}" if bonferroni else "uncorrected"
    p_sym = r"$p_{\mathrm{adj}}$" if bonferroni else r"$p$"
    fig.text(
        0.5, -0.01,
        f"* {p_sym} < 0.05   |   ** {p_sym} < 0.01   |   *** {p_sym} < 0.001  (Paired Wilcoxon n={n_paired_last}, {corr_note})",
        ha='center', fontsize=FONT_SIZE - 5, color='dimgray'
    )

    plt.tight_layout(rect=[0, 0.02, 1, 0.98])
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)


plot_ew_overall_boxplots(
    df_fits, er_params_box, 'Ellison-Ramaty',
    box_dir / f"ER_Coefficients_Overall_EW_Boxplot_{mode_tag}.png"
)
plot_ew_overall_boxplots(
    df_fits, band_params_box, 'Band',
    box_dir / f"Band_Coefficients_Overall_EW_Boxplot_{mode_tag}.png"
)
plot_ew_overall_boxplots(
    df_fits, wg_params_box, 'Wang-Guo',
    box_dir / f"WG_Coefficients_Overall_EW_Boxplot_{mode_tag}.png"
)

print(f"Saved overall East vs. West boxplots to {box_dir}")


#%% Plot Fit Parameter Histograms by NOAA S-Scale (Shared Global X-Axis)
hist_dir = BASE_DIR / "Stat_Plots" / "By_S_Scale"
hist_dir.mkdir(parents=True, exist_ok=True)

er_global_bins = compute_global_bins(df_fits, er_params_hist, bins=20, bins_per_decade=4)
band_global_bins = compute_global_bins(df_fits, band_params_hist, bins=20, bins_per_decade=4)
wg_global_bins = compute_global_bins(df_fits, wg_params_hist, bins=20, bins_per_decade=4)

s_scale_order = ['Below S1', 'S1', 'S2', 'S3', 'S4', 'S5']

for s_scale in s_scale_order:
    df_scale = df_fits[df_fits['S_Scale'] == s_scale]
    if df_scale.empty:
        continue

    safe_name = s_scale.replace(' ', '_')
    n_events = df_scale['Event'].nunique()
    label_str = f"{s_scale} ({n_events} events)"

    plot_param_histograms(
        df_scale, er_params_hist, 'Ellison-Ramaty',
        hist_dir / f"ER_Parameters_Hist_{safe_name}_{mode_tag}.png",
        title_suffix=label_str,
        global_bins=er_global_bins
    )
    plot_param_histograms(
        df_scale, band_params_hist, 'Band',
        hist_dir / f"Band_Parameters_Hist_{safe_name}_{mode_tag}.png",
        title_suffix=label_str,
        global_bins=band_global_bins
    )
    plot_param_histograms(
        df_scale, wg_params_hist, 'Wang-Guo',
        hist_dir / f"WG_Parameters_Hist_{safe_name}_{mode_tag}.png",
        title_suffix=label_str,
        global_bins=wg_global_bins
    )

print(f"Saved per-S-Scale parameter histograms to {hist_dir}")


#%% East vs. West Statistical Comparison by NOAA S-Scale
per_scale_rows = []

for s_scale in s_scale_order:
    df_scale = df_fits[df_fits['S_Scale'] == s_scale]
    if df_scale.empty:
        continue

    for col, model, is_log in ALL_PARAMS_TO_TEST:
        piv = df_scale.pivot_table(
            index=['Event', 'Satellite'],
            columns='Orientation',
            values=col,
            aggfunc='first'
        )

        if {'East', 'West'}.issubset(piv.columns):
            paired = piv[['East', 'West']].dropna()
            if is_log:
                paired = paired[(paired['East'] > 0) & (paired['West'] > 0)]
        else:
            paired = pd.DataFrame(columns=['East', 'West'])

        n_pairs = len(paired)
        wilcoxon_p = np.nan
        med_delta = np.nan

        if n_pairs >= 5:
            if is_log:
                diff = np.log10(paired['West'] / paired['East'])
                med_delta = (paired['West'] / paired['East']).median()
            else:
                diff = paired['West'] - paired['East']
                med_delta = diff.median()

            if not np.allclose(diff, 0):
                _, wilcoxon_p = wilcoxon(diff, alternative='two-sided')

        east_all = df_scale.loc[df_scale['Orientation'] == 'East', col].dropna()
        west_all = df_scale.loc[df_scale['Orientation'] == 'West', col].dropna()
        if is_log:
            east_all = east_all[east_all > 0]
            west_all = west_all[west_all > 0]

        mwu_p = np.nan
        if len(east_all) >= 3 and len(west_all) >= 3:
            _, mwu_p = mannwhitneyu(east_all, west_all, alternative='two-sided')

        per_scale_rows.append({
            'S_Scale': s_scale,
            'Model': model,
            'Parameter': col,
            'Scale': 'Ratio (W/E)' if is_log else 'Diff (W-E)',
            'N_Pairs': n_pairs,
            'East_Med': paired['East'].median() if n_pairs > 0 else np.nan,
            'West_Med': paired['West'].median() if n_pairs > 0 else np.nan,
            'Med_W_vs_E': med_delta,
            'Wilcoxon_p': wilcoxon_p,
            'Sig_05': (wilcoxon_p < 0.05) if pd.notna(wilcoxon_p) else False,
            'MWU_p_Unpaired': mwu_p,
        })

df_ew_per_scale = pd.DataFrame(per_scale_rows)
df_ew_per_scale.to_csv(hist_dir / f"East_West_Parameter_Stats_By_S_Scale_{mode_tag}.csv", index=False)

for s_scale in s_scale_order:
    df_out = df_ew_per_scale[df_ew_per_scale['S_Scale'] == s_scale]
    if df_out.empty:
        continue
    n_events = df_fits.loc[df_fits['S_Scale'] == s_scale, 'Event'].nunique()
    print(f"\n{'='*90}")
    print(f"East vs. West Stats — {s_scale} ({n_events} unique events)")
    print(f"{'='*90}")
    print(df_out.drop(columns=['S_Scale']).to_string(index=False, float_format=lambda x: f"{x:.4g}"))


#%% Side-by-Side Boxplots with Whole-Figure Bonferroni Wilcoxon Annotations (S1–S4)
target_scales = ['S1', 'S2', 'S3', 'S4']


def plot_s_scale_boxplots(df_sub, params, model_name, save_path, bonferroni=True, min_n=5):
    n_params = len(params)
    ncols = 3
    nrows = int(np.ceil(n_params / ncols))

    fig_height = 5.5 * nrows + 1.5
    fig = plt.figure(figsize=(7 * ncols, fig_height), layout='constrained')
    fig.get_layout_engine().set(h_pad=0.15, w_pad=0.15)
    fig.suptitle(
        f"{model_name} Fit Coefficients Across NOAA S-Scales",
        fontweight='bold'
    )

    subfig = fig.subfigures(1, 1)
    axes = subfig.subplots(nrows, ncols)
    axes = np.atleast_1d(axes).ravel()

    df_s14 = df_sub[df_sub['S_Scale'].isin(target_scales)].copy()
    rng = np.random.default_rng(42)

    offsets = {'East': -0.18, 'West': 0.18}
    box_width = 0.32

    xtick_labels = [
        f"{sc}\n(n={df_s14.loc[df_s14['S_Scale'] == sc, 'Event'].nunique()})"
        for sc in target_scales
    ]

    panel_tests = []
    tested_scales_all = set()

    for ax, (col, ylabel, is_log, from_log10) in zip(axes, params):
        tested_pairs = []

        for i, sc in enumerate(target_scales):
            df_sc = df_s14[df_s14['S_Scale'] == sc]
            pair_max_vals = []

            for orient in ['East', 'West']:
                vals = df_sc.loc[df_sc['Orientation'] == orient, col].dropna()
                if from_log10:
                    vals = 10.0 ** vals
                if is_log:
                    vals = vals[vals > 0]
                vals = vals.to_numpy(dtype=float)

                if len(vals) == 0:
                    continue

                pair_max_vals.append(np.max(vals))
                pos = i + offsets[orient]
                color = orient_colors[orient]

                ax.boxplot(
                    [vals],
                    positions=[pos],
                    widths=box_width,
                    patch_artist=True,
                    showfliers=False,
                    boxprops=dict(facecolor=color, edgecolor='black', alpha=0.55, linewidth=1.2),
                    medianprops=dict(color='black', linewidth=2.0),
                    whiskerprops=dict(color='black', linewidth=1.2),
                    capprops=dict(color='black', linewidth=1.2),
                    zorder=3
                )

                jitter = rng.uniform(-0.07, 0.07, size=len(vals))
                ax.scatter(
                    np.full(len(vals), pos) + jitter,
                    vals,
                    color=color, edgecolor='black', linewidth=0.6,
                    s=35, alpha=0.8, zorder=4
                )

            piv = df_sc.pivot_table(
                index=['Event', 'Satellite'],
                columns='Orientation',
                values=col,
                aggfunc='first'
            )
            if {'East', 'West'}.issubset(piv.columns) and pair_max_vals:
                paired = piv[['East', 'West']].dropna()
                if from_log10:
                    diff = paired['West'] - paired['East']
                elif is_log:
                    paired = paired[(paired['East'] > 0) & (paired['West'] > 0)]
                    diff = np.log10(paired['West'] / paired['East'])
                else:
                    diff = paired['West'] - paired['East']

                if len(paired) >= min_n and not np.allclose(diff, 0):
                    _, raw_p = wilcoxon(diff, alternative='two-sided')
                    tested_pairs.append((i, max(pair_max_vals), raw_p))
                    tested_scales_all.add(sc)

        if is_log:
            ax.set_yscale('log')
            ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
            ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))

        ax.set_xticks(range(len(target_scales)))
        ax.set_xticklabels(xtick_labels, fontsize=FONT_SIZE - 3)
        ax.set_xlim(-0.55, len(target_scales) - 0.45)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis='y', linestyle='--', alpha=0.4)

        panel_tests.append((ax, is_log, tested_pairs))

    total_tests = sum(len(tp) for _, _, tp in panel_tests)
    m_tests = total_tests if bonferroni else 1

    for ax, is_log, tested_pairs in panel_tests:
        sig_annotations = []
        for x_idx, pair_top, raw_p in tested_pairs:
            p_adj = min(raw_p * m_tests, 1.0)
            stars = p_to_stars(p_adj)
            if stars:
                sig_annotations.append((x_idx, pair_top, stars))

        if not sig_annotations:
            continue

        ymin, ymax = ax.get_ylim()
        max_annot_top = ymax

        for x_idx, pair_top, stars in sig_annotations:
            x1 = x_idx + offsets['East']
            x2 = x_idx + offsets['West']

            if is_log:
                log_span = np.log10(ymax) - np.log10(ymin)
                y_base = pair_top * (10 ** (0.04 * log_span))
                y_tip = y_base * (10 ** (0.03 * log_span))
                y_txt = y_tip * (10 ** (0.01 * log_span))
                max_annot_top = max(max_annot_top, y_txt * (10 ** (0.10 * log_span)))
            else:
                y_span = ymax - ymin
                y_base = pair_top + 0.04 * y_span
                y_tip = y_base + 0.03 * y_span
                y_txt = y_tip + 0.01 * y_span
                max_annot_top = max(max_annot_top, y_txt + 0.10 * y_span)

            ax.plot([x1, x1, x2, x2], [y_base, y_tip, y_tip, y_base],
                    color='black', linewidth=1.3, zorder=5)
            ax.text(x_idx, y_txt, stars, ha='center', va='bottom',
                    fontsize=FONT_SIZE - 3, fontweight='bold', color='black', zorder=6)

        ax.set_ylim(ymin, max_annot_top)

    for ax in axes[n_params:]:
        ax.set_visible(False)

    legend_handles = [
        Patch(facecolor=orient_colors['East'], edgecolor='black', alpha=0.6, label='East'),
        Patch(facecolor=orient_colors['West'], edgecolor='black', alpha=0.6, label='West'),
    ]
    subfig.legend(
        handles=legend_handles,
        loc='outside upper center',
        ncol=2,
        frameon=True,
        fontsize=FONT_SIZE - 2
    )

    tested_ordered = [sc for sc in target_scales if sc in tested_scales_all]
    scales_str = ", ".join(tested_ordered) if tested_ordered else "none"
    corr_note = (
        f"Bonferroni m={total_tests} figure-wide; tested: {scales_str}"
        if bonferroni else f"uncorrected; tested: {scales_str}"
    )
    p_sym = r"$p_{\mathrm{adj}}$" if bonferroni else r"$p$"
    subfig.supxlabel(
        f"* {p_sym} < 0.05   |   ** {p_sym} < 0.01   |   *** {p_sym} < 0.001  (Paired Wilcoxon, {corr_note}, n >= {min_n})",
        fontsize=FONT_SIZE - 5,
        color='dimgray'
    )

    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)


plot_s_scale_boxplots(
    df_fits, er_params_box, 'Ellison-Ramaty',
    box_dir / f"ER_Coefficients_By_S_Scale_Boxplot_{mode_tag}.png"
)
plot_s_scale_boxplots(
    df_fits, band_params_box, 'Band',
    box_dir / f"Band_Coefficients_By_S_Scale_Boxplot_{mode_tag}.png"
)
plot_s_scale_boxplots(
    df_fits, wg_params_box, 'Wang-Guo',
    box_dir / f"WG_Coefficients_By_S_Scale_Boxplot_{mode_tag}.png"
)

print(f"Saved annotated S-Scale boxplots to {box_dir}")


#%% Kruskal-Wallis Test: Does East–West Anisotropy Scale with NOAA S-Scale (S1–S4)?
df_s14 = df_fits[df_fits['S_Scale'].isin(target_scales)].copy()
kw_rows = []

for col, model, is_log in ALL_PARAMS_TO_TEST:
    piv = df_s14.pivot_table(
        index=['Event', 'Satellite', 'S_Scale'],
        columns='Orientation',
        values=col,
        aggfunc='first'
    ).reset_index()

    if not {'East', 'West'}.issubset(piv.columns):
        continue

    paired = piv.dropna(subset=['East', 'West']).copy()
    if is_log:
        paired = paired[(paired['East'] > 0) & (paired['West'] > 0)]
        paired['Delta'] = paired['West'] / paired['East']
    else:
        paired['Delta'] = paired['West'] - paired['East']

    groups = []
    scale_meds = {}
    scale_counts = {}

    for sc in target_scales:
        vals = paired.loc[paired['S_Scale'] == sc, 'Delta'].dropna().to_numpy(dtype=float)
        scale_counts[sc] = len(vals)
        scale_meds[sc] = np.median(vals) if len(vals) > 0 else np.nan
        if len(vals) >= 2:
            groups.append(vals)

    kw_stat, kw_p = (np.nan, np.nan)
    if len(groups) >= 2:
        kw_stat, kw_p = kruskal(*groups)

    row = {
        'Model': model,
        'Parameter': col,
        'Metric': 'Ratio (W/E)' if is_log else 'Diff (W-E)',
        'KW_H': kw_stat,
        'KW_p': kw_p,
        'Sig_05': (kw_p < 0.05) if pd.notna(kw_p) else False,
    }
    for sc in target_scales:
        row[f'{sc}_Med(n)'] = (
            f"{scale_meds[sc]:.3g} ({scale_counts[sc]})"
            if pd.notna(scale_meds[sc]) else f"NaN ({scale_counts[sc]})"
        )

    kw_rows.append(row)

df_kw = pd.DataFrame(kw_rows)
df_kw.to_csv(hist_dir / f"East_West_Anisotropy_KruskalWallis_S1_S4_{mode_tag}.csv", index=False)

print(f"\n{'='*105}")
print(f"Kruskal-Wallis Test Across S1–S4 on Paired East–West Offsets (mode={mode_tag})")
print(f"{'='*105}")
print(df_kw.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


#%% Do East and West Coefficients Individually Change with NOAA S-Scale (S1–S4)?
orient_scale_rows = []

for orient in ['East', 'West']:
    df_orient = df_fits[df_fits['Orientation'] == orient].copy()
    df_orient_s14 = df_orient[df_orient['S_Scale'].isin(target_scales)]

    for col, model, is_log in ALL_PARAMS_TO_TEST:
        m_tests = MODEL_M[model]

        # 1. Kruskal-Wallis across S1–S4
        groups = []
        scale_meds = {}
        scale_counts = {}

        for sc in target_scales:
            vals = df_orient_s14.loc[df_orient_s14['S_Scale'] == sc, col].dropna()
            if is_log:
                vals = vals[vals > 0]
            vals = vals.to_numpy(dtype=float)

            scale_counts[sc] = len(vals)
            scale_meds[sc] = np.median(vals) if len(vals) > 0 else np.nan
            if len(vals) >= 2:
                groups.append(vals)

        kw_stat, kw_p = (np.nan, np.nan)
        if len(groups) >= 2:
            kw_stat, kw_p = kruskal(*groups)

        # 2. Continuous Spearman vs. Max_PFU_10MeV
        df_sp = df_orient.dropna(subset=[col, 'Max_PFU_10MeV'])
        df_sp = df_sp[df_sp['Max_PFU_10MeV'] > 0]
        if is_log:
            df_sp = df_sp[df_sp[col] > 0]

        rho, sp_p, sp_p_bonf = np.nan, np.nan, np.nan
        if len(df_sp) >= 5:
            res = spearmanr(df_sp['Max_PFU_10MeV'], df_sp[col])
            rho = res.statistic
            sp_p = res.pvalue
            sp_p_bonf = min(sp_p * m_tests, 1.0)

        row = {
            'Orientation': orient,
            'Model': model,
            'Parameter': col,
            'Bonf_m': m_tests,
            'KW_H': kw_stat,
            'KW_p': kw_p,
            'Spearman_rho': rho,
            'Spearman_p': sp_p,
            'Spearman_p_bonf': sp_p_bonf,
            'Sig_Bonf_05': (sp_p_bonf < 0.05) if pd.notna(sp_p_bonf) else False,
        }
        for sc in target_scales:
            row[f'{sc}_Med(n)'] = (
                f"{scale_meds[sc]:.3g} ({scale_counts[sc]})"
                if pd.notna(scale_meds[sc]) else f"NaN ({scale_counts[sc]})"
            )

        orient_scale_rows.append(row)

df_orient_scale = pd.DataFrame(orient_scale_rows)
df_orient_scale.to_csv(hist_dir / f"East_West_Coefficients_vs_S_Scale_{mode_tag}.csv", index=False)

for orient in ['East', 'West']:
    df_out = df_orient_scale[df_orient_scale['Orientation'] == orient].drop(columns=['Orientation'])
    print(f"\n{'='*125}")
    print(f"{orient} Coefficients vs. Storm Scale (mode={mode_tag}, Bonferroni per model: ER m={MODEL_M['Ellison-Ramaty']}, Band m={MODEL_M['Band']}, WG m={MODEL_M['Wang-Guo']})")
    print(f"{'='*125}")
    print(df_out.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


#%% Summary Plot: Spearman Correlation (All Models vs. Peak >10 MeV PFU) — East vs. West
param_labels = {
    'ER_log10_j0':   r'ER: $j_0$',
    'ER_gamma':      r'ER: $\gamma$',
    'ER_E0':         r'ER: $E_0$',
    'Band_log10_j0': r'Band: $j_0$',
    'Band_gamma_a':  r'Band: $\gamma_a$',
    'Band_gamma_b':  r'Band: $\gamma_b$',
    'Band_E0':       r'Band: $E_0$',
    'Band_E_break':  r'Band: $E_{\mathrm{break}}$',
    'WG_log10_j0':   r'WG: $j_0$',
    'WG_gamma':      r'WG: $\gamma$',
    'WG_Ec':         r'WG: $E_c$',
    'WG_alpha':      r'WG: $\alpha$',
}

param_order = list(param_labels.keys())
y_pos = np.arange(len(param_order))
bar_h = 0.36
offsets = {'East': -bar_h / 2, 'West': bar_h / 2}

fig, ax = plt.subplots(figsize=(9, 9.0), layout='constrained')

for orient in ['East', 'West']:
    df_o = df_orient_scale[df_orient_scale['Orientation'] == orient].set_index('Parameter')
    rhos = [df_o.loc[p, 'Spearman_rho'] for p in param_order]
    p_bonfs = [df_o.loc[p, 'Spearman_p_bonf'] for p in param_order]
    sigs = [df_o.loc[p, 'Sig_Bonf_05'] for p in param_order]

    for i, (rho, p_b, sig) in enumerate(zip(rhos, p_bonfs, sigs)):
        y = y_pos[i] + offsets[orient]
        alpha = 0.85 if sig else 0.28
        edge = 'black' if sig else 'gray'

        ax.barh(
            y, rho, height=bar_h,
            color=orient_colors[orient], edgecolor=edge,
            alpha=alpha, linewidth=1.2, zorder=3
        )

        stars = p_to_stars(p_b)
        if stars:
            pad = 0.025 if rho >= 0 else -0.025
            ha = 'left' if rho >= 0 else 'right'
            ax.text(
                rho + pad, y, stars,
                va='center', ha=ha,
                fontsize=FONT_SIZE - 3, fontweight='bold', color='black'
            )

# Dividers between ER (0–2), Band (3–7), and Wang-Guo (8–11)
ax.axhline(2.5, color='gray', linestyle='--', linewidth=1.1, alpha=0.7)
ax.axhline(7.5, color='gray', linestyle='--', linewidth=1.1, alpha=0.7)
ax.axvline(0, color='black', linewidth=1.2, zorder=4)

ax.text(
    0.02, 0.98,
    f"Bonferroni (per orientation):\nER m={MODEL_M['Ellison-Ramaty']}, Band m={MODEL_M['Band']}, WG m={MODEL_M['Wang-Guo']}",
    transform=ax.transAxes,
    ha='left', va='top',
    fontsize=FONT_SIZE - 4, color='gray'
)

ax.set_yticks(y_pos)
ax.set_yticklabels([param_labels[p] for p in param_order], fontsize=FONT_SIZE - 2)
ax.invert_yaxis()
ax.set_xlim(-0.85, 0.85)
ax.set_xlabel(r'Spearman Rank Correlation ($\rho$) vs. Peak >10 MeV PFU', fontweight='bold')
ax.grid(True, axis='x', linestyle='--', alpha=0.4, zorder=0)

legend_handles = [
    Patch(facecolor=orient_colors['East'], edgecolor='black', alpha=0.85, label='East'),
    Patch(facecolor=orient_colors['West'], edgecolor='black', alpha=0.85, label='West'),
    Patch(facecolor='lightgray', edgecolor='gray', alpha=0.35, label='Not Significant'),
]
ax.legend(handles=legend_handles, loc='lower right', frameon=True, fontsize=FONT_SIZE - 4)

fig.suptitle(
    f"Spectral Parameter Scaling with Storm Intensity\n",
    fontweight='bold'
)
fig.supxlabel(
    r"* $p_{\mathrm{adj}}$ < 0.05   |   ** $p_{\mathrm{adj}}$ < 0.01   |   *** $p_{\mathrm{adj}}$ < 0.001",
    fontsize=FONT_SIZE - 5, color='dimgray'
)

save_path = box_dir / f"Spearman_Storm_Scaling_Summary_{mode_tag}.png"
fig.savefig(save_path, dpi=300, bbox_inches='tight')
plt.show()
plt.close(fig)


#%% Summary Plot: Spearman Correlation (Ellison-Ramaty Parameters vs. Peak >10 MeV PFU) — East vs. West
param_labels_er = {
    'ER_log10_j0': r'$j_0$',
    'ER_gamma':    r'$\gamma$',
    'ER_E0':       r'$E_0$',
}

param_order_er = list(param_labels_er.keys())
y_pos_er = np.arange(len(param_order_er))

fig, ax = plt.subplots(figsize=(9, 4.0), layout='constrained')

for orient in ['East', 'West']:
    df_o = df_orient_scale[df_orient_scale['Orientation'] == orient].set_index('Parameter')
    rhos = [df_o.loc[p, 'Spearman_rho'] for p in param_order_er]
    p_bonfs = [df_o.loc[p, 'Spearman_p_bonf'] for p in param_order_er]
    sigs = [df_o.loc[p, 'Sig_Bonf_05'] for p in param_order_er]

    for i, (rho, p_b, sig) in enumerate(zip(rhos, p_bonfs, sigs)):
        y = y_pos_er[i] + offsets[orient]
        alpha = 0.85 if sig else 0.28
        edge = 'black' if sig else 'gray'

        ax.barh(
            y, rho, height=bar_h,
            color=orient_colors[orient], edgecolor=edge,
            alpha=alpha, linewidth=1.2, zorder=3
        )

        stars = p_to_stars(p_b)
        if stars:
            pad = 0.025 if rho >= 0 else -0.025
            ha = 'left' if rho >= 0 else 'right'
            ax.text(
                rho + pad, y, stars,
                va='center', ha=ha,
                fontsize=FONT_SIZE - 3, fontweight='bold', color='black'
            )

ax.axvline(0, color='black', linewidth=1.2, zorder=4)

ax.text(
    0.02, 0.95,
    f"Bonferroni m={MODEL_M['Ellison-Ramaty']} per orientation",
    transform=ax.transAxes,
    ha='left', va='top',
    fontsize=FONT_SIZE - 4, color='gray'
)

ax.set_yticks(y_pos_er)
ax.set_yticklabels([param_labels_er[p] for p in param_order_er], fontsize=FONT_SIZE - 1)
ax.invert_yaxis()
ax.set_xlim(-0.85, 0.85)
ax.set_xlabel(r'Spearman Rank Correlation ($\rho$) vs. Peak >10 MeV PFU', fontweight='bold')
ax.grid(True, axis='x', linestyle='--', alpha=0.4, zorder=0)

ax.legend(handles=legend_handles, loc='lower right', frameon=True, fontsize=FONT_SIZE - 4)

fig.suptitle(
    f"Ellison-Ramaty Parameter Scaling with Storm Intensity\n",
    fontweight='bold'
)
fig.supxlabel(
    r"* $p_{\mathrm{adj}}$ < 0.05   |   ** $p_{\mathrm{adj}}$ < 0.01   |   *** $p_{\mathrm{adj}}$ < 0.001",
    fontsize=FONT_SIZE - 5, color='dimgray'
)

save_path = box_dir / f"Spearman_Storm_Scaling_ER_{mode_tag}.png"
fig.savefig(save_path, dpi=300, bbox_inches='tight')
plt.show()
plt.close(fig)