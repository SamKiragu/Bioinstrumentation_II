"""EBM 501 Assignment 8 - Pan-Tompkins style QRS detector, scoring, latency, HR series.
Run:  python detector.py            (uses synthetic stand-in records)
      python detector.py rec.csv ann.csv fs   (your LMS record: one signal column, annotation sample indices)
"""
import sys, numpy as np
from scipy.signal import butter, sosfilt, sosfreqz, group_delay
FS = 360

# ---------------- stand-in records (only used if no LMS file is supplied) ----------------
def beat(t, a=1.0, tw=0.3):
    g = lambda c, w, h: h*np.exp(-0.5*((t-c)/w)**2)
    return g(-0.2,0.025,0.12)+g(-0.04,0.010,-0.12*a)+g(0,0.012,1.0*a)+g(0.04,0.012,-0.2*a)+g(0.26,0.045,0.30*tw/0.3)

BURSTS=[]
def make_record(minutes=30, noisy=False, seed=0, fs=FS):
    rng = np.random.default_rng(seed); n = int(minutes*60*fs); x = np.zeros(n); ann=[]
    t_beat = 1.0; hr_phase = 0
    while t_beat < minutes*60-1:
        rr = 0.85 + 0.08*np.sin(2*np.pi*t_beat/60) + 0.03*rng.standard_normal()
        if rng.random() < 0.01: rr *= 0.7          # occasional premature beat
        a = 1.0; tw = 0.3
        if noisy:
            a = 0.35 if (int(t_beat//300) % 4 == 2) else 1.0   # amplitude-drop episodes
            tw = 1.0 if (int(t_beat//200) % 5 == 1) else 0.3   # tall-T episodes
        i0 = int(t_beat*fs); k = np.arange(max(0,i0-int(.4*fs)), min(n,i0+int(.6*fs)))
        x[k] += beat((k-i0)/fs, a, tw); ann.append(i0); t_beat += rr
    t = np.arange(n)/fs
    x += 0.02*rng.standard_normal(n)
    if noisy:
        x += 0.5*np.sin(2*np.pi*0.25*t)+0.2*np.sin(2*np.pi*0.1*t)         # baseline wander
        x += 0.10*np.sin(2*np.pi*50*t)                                    # mains
        x += 0.06*rng.standard_normal(n)                                   # EMG-like broadband
        for s in rng.uniform(20, minutes*60-20, 45):                       # motion-artefact bursts
            k = (t > s) & (t < s+rng.uniform(.2,.6)); BURSTS.append((s, t[k][-1]))
            x[k] += rng.choice([-1,1])*rng.uniform(.7,1.6)*np.sin(2*np.pi*rng.uniform(4,10)*(t[k]-s))*np.hanning(k.sum())
    return x, np.array(ann)

# ---------------- detector ----------------
def detect(x, fs=FS, searchback=False, tslope=False, order=2, k=0.25, mwi_ms=150):
    sos = butter(order, [5/(fs/2), 15/(fs/2)], 'band', output='sos')
    bp = sosfilt(sos, x)                                   # causal, as in a real monitor
    d = np.zeros_like(bp); d[2:-2] = (2*bp[4:]+bp[3:-1]-bp[1:-3]-2*bp[:-4])/8   # 5-point derivative
    sq = d**2
    N = int(mwi_ms/1000*fs); mwi = np.convolve(sq, np.ones(N)/N)[:len(sq)]
    pk = np.where((mwi[1:-1] > mwi[:-2]) & (mwi[1:-1] >= mwi[2:]))[0]+1
    spki = np.percentile(mwi[:int(8*fs)], 99)*0.5; npki = np.mean(mwi[:int(8*fs)])
    detect.dec=[]; thr = npki+k*(spki-npki); last=-10**9; dets=[]; cand=[]; rr=[int(0.8*fs)]
    def loc(p):
        lo = max(0,p-int(0.15*fs)); return lo+int(np.argmax(np.abs(bp[lo:p+1])))
    for p in pk:
        if searchback and dets and p-last > 1.66*np.mean(rr[-8:]) and cand:
            c = max(cand, key=lambda q: mwi[q])            # best sub-threshold peak since last beat
            if mwi[c] > 0.5*thr and c-last > 0.200*fs:
                detect.dec.append(c); r = loc(c); spki = 0.25*mwi[c]+0.75*spki; rr.append(c-last); dets.append(r); last=c; thr = npki+k*(spki-npki)
            cand=[]
        if mwi[p] > thr:
            if p-last < 0.200*fs: continue                  # refractory blanking
            r = loc(p); detect.dec.append(p)
            if tslope and dets and (r-dets[-1]) < 0.360*fs: 
                a = np.max(np.abs(d[max(0,r-int(.05*fs)):r+int(.05*fs)])); b = np.max(np.abs(d[max(0,dets[-1]-int(.05*fs)):dets[-1]+int(.05*fs)]))
                if a < 0.5*b: npki = 0.125*mwi[p]+0.875*npki; continue
            spki = 0.125*mwi[p]+0.875*spki; 
            if last>0: rr.append(p-last)
            dets.append(r); last=p; cand=[]
        else:
            npki = 0.125*mwi[p]+0.875*npki; cand.append(p)
        thr = npki+k*(spki-npki)
    return np.array(dets), bp, mwi

def score(det, ann, fs=FS, tol=0.150):
    tol=int(tol*fs); used=set(); tp=0; fp_idx=[]
    for d in det:
        j = np.argmin(np.abs(ann-d))
        if abs(ann[j]-d) <= tol and j not in used: used.add(j); tp += 1
        else: fp_idx.append(d)
    fn_idx = np.array([a for j,a in enumerate(ann) if j not in used]); fp=len(det)-tp; fn=len(ann)-tp
    return dict(TP=tp,FP=fp,FN=fn,Se=tp/(tp+fn),PPV=tp/(tp+fp)), np.array(fp_idx), fn_idx

def latency(fs=FS):
    sos = butter(2,[5/(fs/2),15/(fs/2)],'band',output='sos')
    w = np.array([5,10,15.]); from scipy.signal import sosfreqz
    f,_ = sosfreqz(sos,worN=[2*np.pi*q/fs for q in w]); 
    # group delay of cascade via numerical derivative of unwrapped phase
    ww = np.linspace(2*np.pi*4/fs, 2*np.pi*16/fs, 400); _,h = sosfreqz(sos, worN=ww)
    gd = -np.gradient(np.unwrap(np.angle(h)), ww)/fs*1000
    bp = np.interp(2*np.pi*10/fs, ww, gd); der = 2/fs*1000; mw = (int(.15*fs)-1)/2/fs*1000
    return bp, der, mw

def hr_series(det, fs=FS):
    t = det[1:]/fs; return t, 60/(np.diff(det)/fs)

if __name__ == "__main__":
    import json
    if len(sys.argv) > 3:
        fs=int(sys.argv[3]); rec={'LMS record':(np.loadtxt(sys.argv[1],delimiter=',',ndmin=1), np.loadtxt(sys.argv[2],dtype=int))}
    else:
        rec={'clean':make_record(noisy=False,seed=1), 'noisy':make_record(noisy=True,seed=2)}
    for mod in (False, True):
        kw=dict(searchback=mod)
        for name,(x,a) in rec.items():
            det,_,_ = detect(x, **kw); s,fp,fn = score(det,a)
            hrs=(len(x)/FS)/3600
            print(f"{'search-back' if mod else 'baseline':9s}{name:6s} beats={len(a)} det={len(det)} {s} FP/h={s['FP']/hrs:.0f}")
    print("latency ms (bandpass@10Hz, derivative, MWI):", latency())
