"""EBM 501 Assignment 8 - run the detector on records A and B.
Usage: python run_records.py FOLDER [fs]     (FOLDER holds record_A.csv, annotations_A.csv, record_B.csv, annotations_B.csv)
fs defaults to 500 S/s (assumed; check the LMS)."""
import sys, numpy as np, detector as D
folder = sys.argv[1] if len(sys.argv) > 1 else '.'
fs = int(sys.argv[2]) if len(sys.argv) > 2 else 500
rec = {}
for k in 'AB':
    x = np.loadtxt(f'{folder}/record_{k}.csv', delimiter=',', skiprows=1)[:, 1]
    a = np.loadtxt(f'{folder}/annotations_{k}.csv', delimiter=',', skiprows=1, usecols=0, dtype=int)
    rec[k] = (x, a)
hrs = len(rec['A'][0]) / fs / 3600
print('--- threshold fraction k: tuned on the first half of B, checked on the second half')
x, a = rec['B']; h = len(x)//2
for kk in (0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6):
    det, _, _ = D.detect(x, fs=fs, k=kk)
    s1, _, _ = D.score(det[det < h], a[a < h], fs=fs); s2, _, _ = D.score(det[det >= h], a[a >= h], fs=fs)
    print(f'k={kk}: B first half FP/FN {s1["FP"]}/{s1["FN"]}   second half FP/FN {s2["FP"]}/{s2["FN"]}')
print('--- full records')
for name, kw in (('baseline', {}), ('k=0.5', dict(k=0.5)), ('search-back', dict(searchback=True))):
    for k in 'AB':
        x, a = rec[k]; det, _, _ = D.detect(x, fs=fs, **kw); s, _, _ = D.score(det, a, fs=fs); dec = np.array(D.detect.dec)
        lag = [(dec[i] - a[np.argmin(abs(a - d))]) / fs * 1000 for i, d in enumerate(det)]
        t, hr = D.hr_series(det, fs)
        print(f'{name:11s} {k}: det={len(det)} TP={s["TP"]} FP={s["FP"]} FN={s["FN"]} Se={s["Se"]*100:.1f}% PPV={s["PPV"]*100:.1f}% FP/h={s["FP"]/hrs:.0f} '
              f'| HR>200: {(hr>200).sum()} <30: {(hr<30).sum()} | decision lag median {np.median(lag):.0f} ms p95 {np.percentile(lag,95):.0f} ms')
