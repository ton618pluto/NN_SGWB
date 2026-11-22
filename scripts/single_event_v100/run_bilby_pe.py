"""Zero-spin injection recovery using Bilby/Dynesty; edit settings below."""
from pathlib import Path
import json
import numpy as np

# ==================== 参数都在这里修改 ====================
EVENT_DIR = Path(__file__).resolve().parent / 'runs/v100_single_event/single_event/pop00000_noise00001/short_event'
#OUTPUT_DIR = EVENT_DIR / 'bilby_pe'
OUTPUT_DIR = EVENT_DIR / 'bilby_pe_dynesty30'
LABEL = 'single_event_nonspinning'
NLIVE = 500
DLOGZ = 0.5
NPOOL = 4  # 服务器 CPU 进程数；内存不足时改为 1
WALKS = 25
SEED = 20261122
RESUME = True  # 同目录中断后继续采样；改先验/数据时必须换 OUTPUT_DIR
# 当前是已知模拟注入的局部恢复实验：先验范围参考真值，但参数均自由采样。
# 这些范围不是适用于未知真实事件的盲搜先验。
CHIRP_MASS_FACTORS = (0.9, 1.1)
MASS_RATIO_FACTORS = (0.5, 1.5)
DISTANCE_FACTORS = (0.25, 4.0)
TIME_HALF_WIDTH = 0.1  # 合并时间真值两侧，单位秒
CORNER_PARAMETERS = ['chirp_mass', 'mass_ratio', 'luminosity_distance',
                     'theta_jn', 'ra', 'dec', 'psi', 'phase', 'geocent_time']
# ==========================================================


def mass_truth(injection):
    m1, m2 = injection['mass_1'], injection['mass_2']
    return dict(injection, chirp_mass=(m1*m2)**.6/(m1+m2)**.2, mass_ratio=m2/m1)


def build_priors(bilby, truth):
    U = bilby.core.prior.Uniform
    priors = bilby.core.prior.PriorDict()
    priors['chirp_mass'] = U(truth['chirp_mass']*CHIRP_MASS_FACTORS[0],
                             truth['chirp_mass']*CHIRP_MASS_FACTORS[1], name='chirp_mass', unit='solar_mass')
    priors['mass_ratio'] = U(max(.001, truth['mass_ratio']*MASS_RATIO_FACTORS[0]),
                            min(1., truth['mass_ratio']*MASS_RATIO_FACTORS[1]), name='mass_ratio')
    priors['luminosity_distance'] = U(truth['luminosity_distance']*DISTANCE_FACTORS[0],
                                     truth['luminosity_distance']*DISTANCE_FACTORS[1],
                                     name='luminosity_distance', unit='Mpc')
    priors['geocent_time'] = U(truth['geocent_time']-TIME_HALF_WIDTH,
                              truth['geocent_time']+TIME_HALF_WIDTH, name='geocent_time', unit='s')
    priors['theta_jn'] = bilby.core.prior.Sine(name='theta_jn')
    priors['ra'] = U(0, 2*np.pi, name='ra', boundary='periodic')
    priors['dec'] = bilby.core.prior.Cosine(name='dec')
    priors['psi'] = U(0, np.pi, name='psi', boundary='periodic')
    priors['phase'] = U(0, 2*np.pi, name='phase', boundary='periodic')
    for key in ['a_1', 'a_2', 'tilt_1', 'tilt_2', 'phi_12', 'phi_jl']:
        priors[key] = 0.0
    return priors


def check_duration(priors, config):
    # Do not silently wrap long low-mass templates around a 16s FFT segment.
    import lal
    import lalsimulation as ls
    mc = priors['chirp_mass'].minimum
    max_before, max_after = 0., 0.
    for q in np.linspace(priors['mass_ratio'].minimum, priors['mass_ratio'].maximum, 32):
        m1 = mc*(1+q)**.2/q**.6 * lal.MSUN_SI
        m2 = m1*q
        before = ls.SimInspiralChirpTimeBound(config['minimum_frequency'], m1, m2, 0., 0.)
        # Ringdown duration grows with mass; include upper mass end as well.
        for factor in [1., priors['chirp_mass'].maximum/mc]:
            after = ls.SimInspiralMergeTimeBound(m1*factor, m2*factor) + ls.SimInspiralRingdownTimeBound(
                (m1+m2)*factor, ls.SimInspiralFinalBlackHoleSpinBound(0., 0.))
            max_after = max(max_after, float(after))
        max_before = max(max_before, float(before))
    pre_available = priors['geocent_time'].minimum-config['start_time']
    post_available = config['start_time']+config['duration']-priors['geocent_time'].maximum
    if max_before+.25 > pre_available or max_after+.25 > post_available:
        raise ValueError(f'Template prior may exceed this short segment: need before/after '
                         f'{max_before+.25:.3f}/{max_after+.25:.3f}s, available '
                         f'{pre_available:.3f}/{post_available:.3f}s. Re-extract with more '
                         'PADDING_SECONDS, or narrow the mass/time prior explicitly.')


def main():
    import matplotlib
    matplotlib.use('Agg')
    import bilby
    import dynesty
    import corner
    from load_for_bilby import load_event

    if NPOOL < 1 or NLIVE < 100 or TIME_HALF_WIDTH <= 0:
        raise ValueError('Require NPOOL>=1, NLIVE>=100, TIME_HALF_WIDTH>0')
    for factors in [CHIRP_MASS_FACTORS, MASS_RATIO_FACTORS, DISTANCE_FACTORS]:
        if not 0 < factors[0] < 1 < factors[1]:
            raise ValueError('Prior factors must have 0 < lower < 1 < upper')
    np.random.seed(SEED)
    if hasattr(bilby.core.utils, 'random'):
        bilby.core.utils.random.seed(SEED)
    ifos, waveform, injection, config = load_event(EVENT_DIR)
    if any(injection.get(k, 0) != 0 for k in ['a_1', 'a_2']):
        raise ValueError('This script assumes zero-spin injections')
    truth = mass_truth(injection)
    priors = build_priors(bilby, truth)
    check_duration(priors, config)
    # All nine nonspin parameters sampled explicitly; no marginalization.
    likelihood = bilby.gw.likelihood.GravitationalWaveTransient(
        interferometers=ifos, waveform_generator=waveform, priors=priors,
        time_marginalization=False, phase_marginalization=False, distance_marginalization=False)
    likelihood.parameters.update(truth)
    log_lr = float(likelihood.log_likelihood_ratio())
    if not np.isfinite(log_lr):
        raise RuntimeError('Nonfinite likelihood at injection; check waveform/data/config')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    settings = dict(event_dir=str(EVENT_DIR.resolve()), label=LABEL, nlive=NLIVE, dlogz=DLOGZ,
                    npool=NPOOL, walks=WALKS, seed=SEED, config=config,
                    prior_factors=dict(chirp_mass=CHIRP_MASS_FACTORS, mass_ratio=MASS_RATIO_FACTORS,
                                       distance=DISTANCE_FACTORS), time_half_width=TIME_HALF_WIDTH,
                    experiment='truth-informed local injection recovery; all nine parameters sampled',
                    bilby_version=bilby.__version__, dynesty_version=dynesty.__version__)
    settings_path = OUTPUT_DIR / 'pe_settings.json'
    if settings_path.exists() and json.loads(settings_path.read_text(encoding='utf-8')) != json.loads(json.dumps(settings)):
        raise ValueError('Saved PE settings differ; choose a new OUTPUT_DIR')
    if not RESUME and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError('Choose a new OUTPUT_DIR or set RESUME=True')
    settings_path.write_text(json.dumps(settings, indent=2), encoding='utf-8')
    priors.to_file(outdir=str(OUTPUT_DIR), label=LABEL)
    print(f'Injection log likelihood ratio: {log_lr:.6f}; sampling nine parameters', flush=True)
    result = bilby.run_sampler(
        likelihood=likelihood, priors=priors, sampler='dynesty',
        nlive=NLIVE, dlogz=DLOGZ, npool=NPOOL, sample='rwalk', walks=WALKS,
        outdir=str(OUTPUT_DIR), label=LABEL, resume=RESUME,
        injection_parameters=truth, plot=False)
    result.posterior.to_csv(OUTPUT_DIR / 'posterior_samples.csv', index=False)
    summary = {}
    for key in CORNER_PARAMETERS:
        lo, median, hi = np.quantile(result.posterior[key].to_numpy(), [.05, .5, .95])
        summary[key] = dict(median=float(median), lower_90=float(lo), upper_90=float(hi),
                            injection=float(truth[key]))
    (OUTPUT_DIR / 'posterior_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    # Bilby produces the figure and draws injection truths as reference lines.
    figure = result.plot_corner(parameters=CORNER_PARAMETERS,
        truths=[truth[k] for k in CORNER_PARAMETERS], filename=str(OUTPUT_DIR / 'corner.png'),
        save=True, quantiles=[.05, .5, .95], show_titles=True,
        levels=(.68, .95), fill_contours=True, plot_datapoints=False)
    if figure is not None:
        figure.savefig(OUTPUT_DIR / 'corner.pdf', bbox_inches='tight')
    print(f'Finished. Posterior samples, summary and corner plots: {OUTPUT_DIR}', flush=True)


if __name__ == '__main__':
    main()
