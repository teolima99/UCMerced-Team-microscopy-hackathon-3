#!/usr/bin/env python3
"""Regression / structural tests of scientific outputs (not proof of nanoscale truth)."""
import json, pathlib, sys, numpy as np
from run_pipeline import observe,transform,inverse,X,Y,DX,N,valid,CORE
d=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'results')
s=json.loads((d/'summary.json').read_text());z=np.load(d/'registered_and_predicted_maps.npz')
p=z['registration_pl_to_afm']
assert np.allclose(observe(np.ones(N),p),1)
a,b=transform(X,Y,p);x,y=inverse(a,b,p);assert np.max(abs(x-X))<1e-10 and np.max(abs(y-Y))<1e-10
for k in ['pl_intensity_counts','pl_nominal_counts','pl_std_counts','pl_p05_counts','pl_p95_counts','pl_multimodal_counts','pl_model_disagreement_counts','pl_lifetime_ns_helper_axis','pl_lifetime_std_ns','pl_lifetime_constant_ns_helper_axis','tfp_us','shift_hz','kpfm_potential_V']:
    assert z[k].shape==N and np.isfinite(z[k]).all(),k
assert (z['pl_intensity_counts']>0).all() and (z['pl_lifetime_ns_helper_axis']>0).all()
assert (z['pl_std_counts']>=0).all() and (z['pl_p05_counts']<=z['pl_p95_counts']).all()
assert (z['pl_lifetime_p05_ns']<=z['pl_lifetime_p95_ns']).all()
assert np.array_equal(z['pl_optical_valid_mask'],valid(p))
assert np.array_equal(z['pl_cv_core'],CORE) and np.isfinite(z['pl_oof_counts'][CORE]).all() and np.isnan(z['pl_oof_counts'][~CORE]).all()
assert z['pl_roi_counts'].shape==(22,40)
assert np.allclose(observe(z['pl_intensity_counts'],p),z['pl_reblurred_counts'])
assert s['raw_recreation_corr']>.99 and s['kpfm_height_corr']>.9
assert s['pl_registration_corr']>s['unregistered_height_corr_core']
assert len(z['lifetime_measured_ns'])==6
assert s['intensity_cv'][s['intensity_model']]['rmse']<s['intensity_cv']['mean']['rmse']
assert s['synthetic_benchmark']['afm_guided_hr']['rmse']<s['synthetic_benchmark']['bilinear_hr']['rmse']
print('PASS: map dimensions, positivity, finite uncertainties, ordering, transform inverse, forward constant conservation, forward consistency, registered overlap, optical holdout coverage, six lifetime labels, baseline comparison and favorable synthetic test.')
