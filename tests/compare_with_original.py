"""Compare the manual workflow with the original implementation on shared data.

Run ``python tests/compare_with_original.py`` from the repository root.
Supply the input directories using these environment variables.

    SPYBLI_ORIGINAL   original extraBLImodules/ directory
    SPYBLI_DATA       directory containing data/<experiment>/ with CSVs and step tables
    SPYBLI_PARAMS     absolute path to nbparams.json (default under SPYBLI_DATA)

This checks the reader, phase processing, reference subtraction and fits
against the same inputs in both implementations. It writes comparison_results.json
under SPYBLI_DATA, replacing any earlier comparison. See the reproducibility
section of ``docs/advanced-usage.md`` for the comparison and
intentional differences. The bundled Nb24 check is in ``test_regression.py``.
"""
import ast
import json
import os
import sys
import warnings

import matplotlib
import numpy as np

matplotlib.use('Agg')

warnings.filterwarnings('ignore')

_original = os.environ.get("SPYBLI_ORIGINAL")
_data = os.environ.get("SPYBLI_DATA")
for _name, _path in (("SPYBLI_ORIGINAL", _original), ("SPYBLI_DATA", _data)):
    if not _path or not os.path.isdir(_path):
        raise SystemExit(f"Set {_name} to a local directory. See the script's input instructions.")

sys.path.insert(0, _original)
# Prefer this checkout to any installed copy.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
os.chdir(_data)

from collections import OrderedDict

import csv_dict
import parse_BLI_data as old
import plotter

plotter.default_parameters['fit_allow_extra_fraction'] = 0

from spyblianalyzer import analysis, io, phases

PARAMS = json.load(open(os.environ.get('SPYBLI_PARAMS', 'nbparams.json')))

results = []          # (area, dataset, detail, n_compared, max_rel, note)


def record(area, dataset, detail, diffs, note=''):
    a = np.array(diffs) if len(diffs) else np.array([0.0])
    results.append((area, dataset, detail, len(diffs), float(a.max()), note))

def reldiff(a, b):
    a, b = float(a), float(b)
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(b), 1e-300)


def compare_dataset(exp, cfg):
    tif = os.path.join('data', exp, cfg['tif'])
    stp = os.path.join('data', exp, cfg['steps'])
    if not (os.path.exists(tif) and os.path.exists(stp)):
        return
    sensors = OrderedDict(cfg['sensors'])
    baseline_ind = int(cfg['baseline'])
    concs = ast.literal_eval(cfg['concs'])
    guess = ast.literal_eval(cfg['guess'])

    # ---------------------------------------------------------- readers
    o_raw = old.read_rawdata_file_New_Program(tif)
    o_raw._equate_to_same_length()
    n_raw = io.read_time_interpolated_data(tif)
    d = []
    o_cols = list(o_raw.HD())
    assert o_cols == list(n_raw.columns), f"{exp}: columns differ {o_cols} vs {list(n_raw.columns)}"
    for c in o_cols:
        ov = np.array([o_raw[k][o_raw.hd[c]] for k in o_raw], dtype=float)
        nv = n_raw[c].to_numpy(dtype=float)
        assert len(ov) == len(nv), f"{exp}: length differs for {c}"
        both = ~(np.isnan(ov) & np.isnan(nv))
        d += [reldiff(x, y) for x, y in zip(ov[both], nv[both], strict=True) if not (np.isnan(x) or np.isnan(y))]
    record('1 raw data reader', exp, f'{len(o_cols)} sensors x {len(o_raw)} rows', d)

    # ------------------------------------------------------ assay steps
    o_steps, o_labels = old.read_AssaySteps_New_Program(stp, return_value_labels=True)
    n_steps = io.read_assay_steps(stp)
    d = []
    for k, row in zip(o_steps, n_steps.iterrows(), strict=True):
        ob = o_steps[k][o_steps.hd['Step Begins']]
        oe = o_steps[k][o_steps.hd['Step Ends']]
        d += [reldiff(row[1]['Step Begins'], ob), reldiff(row[1]['Step Ends'], oe)]
    record('2 assay steps', exp, f'{len(n_steps)} steps', d)

    # --------------------------------------------------- phase splitting
    o_bp, o_bps = old.separate_into_phases(o_raw, o_steps, add_smoothed=True,
                                           window_length=111, polyorder=2,
                                           value_labels=o_labels, save=None)
    n_bp, n_bps = phases.separate_into_phases(n_raw, n_steps, add_smoothed=True,
                                              window_length=111, polyorder=2, verbose=False)
    assert len(o_bps) == len(n_bps), f"{exp}: phase count {len(o_bps)} vs {len(n_bps)}"
    d_meas, d_smooth = [], []
    for ok, nk in zip(o_bps, n_bps, strict=True):
        for col in o_bps[ok]:
            ov = np.asarray(o_bps[ok][col], dtype=float)
            nv = np.asarray(n_bps[nk][col], dtype=float)
            assert len(ov) == len(nv), f"{exp}: phase {ok} col {col} length"
            tgt = d_smooth if col.startswith('Smoothed') else d_meas
            tgt += [reldiff(x, y) for x, y in zip(ov, nv, strict=True)]
    record('3 phase split (measured)', exp, f'{len(o_bps)} phases', d_meas)
    record('4 phase split (smoothed)', exp, f'{len(o_bps)} phases', d_smooth)

    # ------------------------------------------- phase series + alignment
    o_series, n_series, o_sm, n_sm = {}, {}, {}, {}
    for col in list(n_bps[list(n_bps.keys())[baseline_ind]].keys()):
        if col == 'Times':
            continue
        pos = col.replace('Smoothed', '').strip()
        if pos not in sensors:
            continue
        name = sensors[pos]
        o_pd = OrderedDict([('baseline', [o_bps[baseline_ind]['Times'], o_bps[baseline_ind][col]])])
        for j in range(len(o_bps) - baseline_ind - 1):
            st = '' if j == 0 else '%d' % (j // 2)
            o_pd[('association' if j % 2 == 0 else 'dissociation') + st] = [
                o_bps[baseline_ind + 1 + j]['Times'], o_bps[baseline_ind + 1 + j][col]]
        n_pd = phases.build_phase_series(n_bps, col, list(n_bps.keys())[baseline_ind])
        o_al = old.align_phase_dict(o_pd, association_start_time_to_zero=True,
                                    all_merged=False, association_begins_at_zero=False, print_k=False)
        n_al = phases.align(n_pd, association_start_time_to_zero=True,
                            all_merged=False, association_begins_at_zero=False)
        (o_sm if 'Smoothed' in col else o_series)[name] = o_al
        (n_sm if 'Smoothed' in col else n_series)[name] = n_al

    d = []
    for name in o_series:
        for ph in o_series[name]:
            d += [reldiff(x, y) for x, y in zip(o_series[name][ph][1], n_series[name][ph][1], strict=True)]
    record('5 alignment (measured)', exp, f'{len(o_series)} sensors', d)

    # ------------------------------------------------ reference assignment
    name_to_sensor = {v: k for k, v in sensors.items()}
    o_map, o_refs = old.auto_assing_references_from_sensorname(name_to_sensor, cand_ref_names=['reference', 'ref'])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        n_map, n_refs = phases.assign_references(list(name_to_sensor), candidate_keywords=('reference', 'ref'))
    if len(n_refs) > 1:
        # The original paired by name. Record the single-reference CSV policy
        # separately so the count includes only numerical comparisons.
        message = str(caught[0].message) if caught else 'no warning'
        record('6 reference assignment', exp, f'{len(o_refs)} refs found', [],
               f'BY DESIGN: rewrite uses one reference and warns where the original guessed -- {message}')
    else:
        same = (dict(o_map) == dict(n_map)) and (list(o_refs) == list(n_refs))
        record('6 reference assignment', exp, f'{len(o_refs)} refs found', [0.0 if same else 1.0],
               '' if same else f'DIFFERS old={o_map} new={n_map}')

    # ---------------------------------------- alignment variants (untested before)
    d = []
    first = list(o_series)[0]
    o_pd_raw = OrderedDict([(ph, [o_series[first][ph][0].copy(), o_series[first][ph][1].copy()])
                            for ph in o_series[first]])
    for merged in (True, False):
        for zero in (True, False):
            oa = old.align_phase_dict(o_pd_raw, smoothed_dict_to_use=o_sm[first],
                                      all_merged=merged, association_begins_at_zero=zero,
                                      association_start_time_to_zero=True, print_k=False)
            na = phases.align(n_series[first], smoothed_phases=n_sm[first],
                              all_merged=merged, association_begins_at_zero=zero,
                              association_start_time_to_zero=True)
            for ph in oa:
                d += [reldiff(x, y) for x, y in zip(oa[ph][1], na[ph][1], strict=True)]
    record('7 alignment variants', exp, '4 merged/zero combos, smoothed offsets', d)

    # ------------------------------------------------ reference subtraction
    ref = o_map.get(first)
    if ref and ref in o_series:
        o_sub = old.subtract_references(o_series[first], o_sm[ref],
                                        NonSpecific_PhaseDict_aligned=None,
                                        Buffer_NonSpecific_PhaseDict_aligned=None)
        n_sub = phases.subtract_reference(n_series[first], n_sm[ref])
        d = []
        for ph in o_sub:
            d += [reldiff(x, y) for x, y in zip(o_sub[ph][1], n_sub[ph][1], strict=True)]
        record('8 reference subtraction', exp, f'{first} minus {ref}', d)

        # with a non-specific sensor too (never exercised by the notebooks)
        others = [s for s in o_series if s not in (first, ref)]
        if others:
            ns = others[0]
            o_sub2 = old.subtract_references(o_series[first], o_sm[ref],
                                             NonSpecific_PhaseDict_aligned=o_sm[ns],
                                             Buffer_NonSpecific_PhaseDict_aligned=o_sm[ref])
            n_sub2 = phases.subtract_reference(n_series[first], n_sm[ref], n_sm[ns], n_sm[ref])
            d = []
            for ph in o_sub2:
                d += [reldiff(x, y) for x, y in zip(o_sub2[ph][1], n_sub2[ph][1], strict=True)]
            record('9 ref subtraction (+non-specific)', exp, f'{first} minus {ref} and {ns}', d)

    # ------------------------------------------------------- all fit models
    fit_targets = [s for s in o_series if s not in o_refs][:2]
    for model_old, model_new in (('standard', 'standard'), ('Yinf', 'Yinf'),
                                 ('YinfLin', 'YinfLin'), ('YinfFrac', 'YinfFrac'),
                                 ('LOCAL_Rmax', 'localRmax')):
        d = []
        for name in fit_targets:
            afd = csv_dict.Data()
            afd, ofd, _ = old.one_sensor_multiconcentration_fit(
                o_series[name], concs, Kass_Kdiss_guesses=guess, Rmax_guess=None,
                label=name, fit_model=model_old, all_fit_data=afd,
                do_fit_on_smoothed_data=False, fit_window_length=111, fit_polyorder=2,
                sm_jump=20, Remove_last_N_point=None, vgrid=True, fit_CI=False,
                show=False, figure=None)
            plotter.close()
            nf = analysis.fit_concentration_series(
                n_series[name], concs, model=model_new, kass_kdiss_guess=guess,
                Rmax_guess=None, label=name)
            npars = nf.parameters()
            for k in ofd:
                assert k in npars, f"{exp} {model_new}: new result missing {k!r}"
                d.append(reldiff(npars[k][0], ofd[k][0]))
            for k in npars:
                assert k in ofd, f"{exp} {model_new}: new result has extra {k!r}"
        record(f'10 fit model: {model_new}', exp, f'{len(fit_targets)} sensors', d)

    # ---------------------------------------- fit on smoothed data / trimming
    name = fit_targets[0]
    for label, kw_old, kw_new in (
        ('fit_smoothed=True', dict(do_fit_on_smoothed_data=True), dict(fit_smoothed=True)),
        ('remove_last_100', dict(Remove_last_N_point=100), dict(remove_last_n_points=100)),
    ):
        afd = csv_dict.Data()
        base_old = dict(Kass_Kdiss_guesses=guess, Rmax_guess=None, label=name,
                        fit_model='standard', all_fit_data=afd, fit_window_length=111,
                        fit_polyorder=2, sm_jump=20, vgrid=True, fit_CI=False,
                        show=False, figure=None)
        base_old.setdefault('do_fit_on_smoothed_data', False)
        base_old.setdefault('Remove_last_N_point', None)
        base_old.update(kw_old)
        try:
            afd, ofd, _ = old.one_sensor_multiconcentration_fit(o_series[name], concs, **base_old)
        except NameError as e:
            # The original raises here; the rewrite does not. Recorded, not compared.
            plotter.close()
            nf = analysis.fit_concentration_series(n_series[name], concs, model="standard",
                                                   kass_kdiss_guess=guess, Rmax_guess=None,
                                                   label=name, **kw_new)
            ok = nf.result is not None
            record(f"11 {label}", exp, name, [],
                   f"ORIGINAL RAISES NameError: {e} | rewrite works: {ok}")
            continue
        plotter.close()
        nf = analysis.fit_concentration_series(n_series[name], concs, model='standard',
                                               kass_kdiss_guess=guess, Rmax_guess=None,
                                               label=name, **kw_new)
        npars = nf.parameters()
        d = [reldiff(npars[k][0], ofd[k][0]) for k in ofd if k in npars]
        record(f'11 {label}', exp, name, d)

    # ------------------------------------------------------- plot y/x range
    o_range, o_xr = old.get_plot_range_from_multi_sensor_phase_dict(o_series, dilate_y_range_by_fraction=0.05)
    n_range, n_xr = phases.plot_range(n_series, dilate_y_by=0.05)
    d = [reldiff(n_range[0], o_range[0]), reldiff(n_range[1], o_range[1])]
    record('12 plot range', exp, 'y range', d)

    return True


# ------------------------------------------------------------------ run
datasets = [(e, c) for e, c in PARAMS.items()
            if c['tif'] and c['steps'] and c['baseline'] and c['concs']]
print(f"Comparing {len(datasets)} real datasets\n")
completed = 0
for exp, cfg in datasets:
    print(f"  {exp} ...", flush=True)
    try:
        if compare_dataset(exp, cfg):
            completed += 1
    except AssertionError as e:
        record('!! STRUCTURAL', exp, str(e)[:90], [1.0], 'ASSERTION')
        print(f"     STRUCTURAL DIFFERENCE: {e}", flush=True)
    except Exception as e:
        record('!! ERROR', exp, f'{type(e).__name__}: {e}'[:90], [1.0], 'EXCEPTION')
        print(f"     ERROR: {type(e).__name__}: {e}", flush=True)

json.dump([list(r) for r in results], open('comparison_results.json', 'w'), indent=1)

# ------------------------------------------------------------- summary
print("\n" + "=" * 92)
print(f"{'area':<34}{'datasets':>9}{'numbers':>11}{'worst rel diff':>17}")
print("=" * 92)
by_area = {}
for area, ds, _detail, n, mx, note in results:
    a = by_area.setdefault(area, {'n': 0, 'max': 0.0, 'ds': set(), 'notes': []})
    a['n'] += n
    a['max'] = max(a['max'], mx)
    a['ds'].add(ds)
    if note:
        a['notes'].append(f'{ds}: {note}')
for area in sorted(by_area):
    a = by_area[area]
    flag = 'EXACT' if a['max'] == 0 else ('ok' if a['max'] < 1e-6 else '*** CHECK ***')
    print(f"{area:<34}{len(a['ds']):>9}{a['n']:>11,}{a['max']:>13.2e}  {flag}")
    for note in a['notes'][:3]:
        print(f"    {note}")
total = sum(a['n'] for a in by_area.values())
worst = max(a['max'] for a in by_area.values())
print("=" * 92)
print(f"{'TOTAL':<34}{completed:>9}{total:>11,}{worst:>13.2e}")
