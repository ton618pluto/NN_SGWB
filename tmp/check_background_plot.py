import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/single_event_v100'))
import compare_noise_background as bg
out = Path(__file__).resolve().parent / 'background_plot_check'
out.mkdir(exist_ok=True)
rng = np.random.default_rng(16)
base = np.sqrt(rng.chisquare(4, 80))
scores = dict(original=base, reduced_noise=base.copy(), denoised=base * .8)
reports = {}
for case, event in zip(bg.CASES, [4.2, 34.4, 3.48]):
    reports[case] = dict(event_network_snr=event,
                        **bg.summarize_background(event, scores[case], .05))
bg.plot_background(out, scores, reports, .05)
print('Rendered:', ', '.join(p.name for p in out.iterdir()))
