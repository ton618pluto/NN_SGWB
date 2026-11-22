"""Replot saved Bilby posterior with 68% and 95% credible contours."""
from pathlib import Path
import json
import numpy as np

# Change only these settings; no command-line arguments are required.
HERE = Path(__file__).resolve().parent
EVENT_DIR = HERE / 'runs/v100_single_event/single_event/pop00000_noise00001'
RESULT_DIRS = {
    'Original': EVENT_DIR / 'short_event/bilby_pe_dynesty30',
    'Denoised': EVENT_DIR / 'denoised_comparison/short_event/bilby_pe_dynesty30',
}
LEVELS = (0.68, 0.95)
SHOW_TRUTH = True
PARAMETERS = ['chirp_mass', 'mass_ratio', 'luminosity_distance',
              'theta_jn', 'ra', 'dec', 'psi', 'phase', 'geocent_time']
LABELS = ['$\\mathcal{M}\\,[M_\\odot]$', '$q$', '$d_L\\,[\\mathrm{Mpc}]$', '$\\theta_{JN}$', '$\\mathrm{RA}$', '$\\mathrm{DEC}$', '$\\psi$', '$\\phi$', '$t_c\\,[\\mathrm{s}]$']


def plot_result(result_dir, name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import corner

    samples = np.atleast_1d(np.genfromtxt(
        result_dir / 'posterior_samples.csv', delimiter=',', names=True))
    matrix = np.column_stack([samples[p] for p in PARAMETERS])
    matrix = matrix[np.isfinite(matrix).all(axis=1)]
    if len(matrix) < 2 or np.any(np.ptp(matrix, axis=0) == 0):
        raise ValueError('Need finite posterior samples with varying parameters')
    truths = None
    if SHOW_TRUTH:
        injection = json.loads((result_dir.parent / 'injection_parameters.json').read_text(encoding='utf-8'))
        m1, m2 = injection['mass_1'], injection['mass_2']
        injection.update(chirp_mass=(m1*m2)**.6/(m1+m2)**.2, mass_ratio=m2/m1)
        truths = [injection[p] for p in PARAMETERS]
    ranges = []
    for i in range(matrix.shape[1]):
        low, high = float(matrix[:, i].min()), float(matrix[:, i].max())
        if truths is not None:
            low, high = min(low, truths[i]), max(high, truths[i])
        margin = .03*(high-low)
        ranges.append((low-margin, high+margin))
    with plt.rc_context({'font.family': 'serif', 'font.size': 11}):
        fig = corner.corner(
            matrix, labels=LABELS, range=ranges, color='#2468A2',
            bins=40, smooth=1.0, smooth1d=1.0,
            levels=LEVELS, plot_datapoints=False, plot_density=False,
            fill_contours=True, plot_contours=True,
            contour_kwargs={'linewidths': 1.3},
            hist_kwargs={'linewidth': 1.5},
            show_titles=True, title_fmt='.3g',
            quantiles=[.05, .5, .95], title_quantiles=[.05, .5, .95],
            truths=truths, truth_color='#D55E00',
            label_kwargs={'fontsize': 13}, title_kwargs={'fontsize': 10})
        fig.set_size_inches(15, 15)
        fig.text(.73, .95, name, fontsize=14)
        fig.text(.73, .92, 'Contours: 68% and 95%\nTitles: median and 90% equal-tail interval', fontsize=11)
        for ax in fig.axes:
            ax.tick_params(labelsize=9)
        output_stem = result_dir / 'corner_paper_68_95'
        fig.savefig(str(output_stem)+'.png', dpi=300, bbox_inches='tight')
        fig.savefig(str(output_stem)+'.pdf', bbox_inches='tight')
        plt.close(fig)
    print(f'{name}: saved {output_stem}.png and {output_stem}.pdf', flush=True)


def main():
    completed, missing = [], []
    for name, result_dir in RESULT_DIRS.items():
        if not (result_dir / 'posterior_samples.csv').is_file():
            missing.append(name)
            print(f'{name}: posterior samples missing; finish PE first: {result_dir}', flush=True)
            continue
        plot_result(result_dir, name)
        completed.append(name)
    print(f'Plots completed: {completed}; missing results: {missing}', flush=True)
    if not completed:
        raise FileNotFoundError('No posterior_samples.csv found in either configured result directory')


if __name__ == '__main__':
    main()
