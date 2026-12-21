"""Streaming filters and raw signal checks, in microvolts."""
from collections import deque
import numpy as np
from scipy import signal

FS=256
N=5*FS
NAMES=('TP9','AF7','AF8','TP10')
SOS=np.vstack((signal.tf2sos(*signal.iirnotch(50,30,fs=FS)),
               signal.butter(4,[1,40],btype='bandpass',fs=FS,output='sos')))
ZI=signal.sosfilt_zi(SOS)

def spectrum(y):
    """Welch with one-second Hann segments and 50% overlap, discard incomplete segments."""
    windows=np.lib.stride_tricks.sliding_window_view(y,FS,axis=0)[::128]
    clean=windows[np.isfinite(windows).all(axis=1)]
    if not len(clean): return np.full(129,np.nan)
    return signal.periodogram(clean,fs=FS,window='hann',axis=-1)[1].mean(0)

def quality(raw,filt):
    psd=np.array([[spectrum(v) for v in (r,f)] for r,f in zip(raw.T,filt.T)])
    rms=np.sqrt(psd[:,:,49:52].sum(2))
    result=[]
    for i,ch in enumerate(raw.T):
        valid=ch[np.isfinite(ch)]
        missing=len(ch)-len(valid)
        std=valid.std() if len(valid) else np.nan
        near=int(np.sum(abs(valid)>=990))
        clip=int(np.sum((valid<=-1000)|(valid>=999.51)))
        flat=any(np.isfinite(b).all() and np.std(b)<1 for b in
                 np.lib.stride_tricks.sliding_window_view(ch,FS)[::64])
        if missing: label,level="Thiếu mẫu",2
        elif clip: label,level="Chạm trần",2
        elif near: label,level="Sát ngưỡng",2
        elif flat: label,level="Phẳng",2
        elif rms[i,0]>20: label,level="Nhiễu 50 Hz",2
        elif std>100 or np.ptp(valid)>350: label,level="Biên độ lớn",2
        elif rms[i,0]>5 or std>50: label,level="Cần xem",1
        else: label,level="Ổn định",0
        result.append(dict(name=NAMES[i],label=label,level=level,missing=missing,
                           std=float(std),near=near,clip=clip,flat=bool(flat),
                           line=rms[i].tolist()))
    return result,psd

class Processor:
    def __init__(self):
        self.raw=deque(maxlen=N)
        self.filt=deque(maxlen=N)
        self.state=[None]*4
        self.lost=np.zeros(4,int)
        self.last=None
        self.gaps=0
        self.total=0
        self.after_reset=np.zeros(4,int)

    def add(self,y,t):
        y=np.asarray(y,dtype=float)
        if self.last is not None:
            dt=(t[0]-self.last)*FS
            if dt>1.55 or dt<=0:
                self.gaps+=1
                ns=max(1,round(dt)-1)
                self.lost+=ns
                gap=np.full((min(ns,N),4),np.nan)
                self.raw.extend(gap)
                self.filt.extend(gap)
                self.state=[None]*4
                self.after_reset[:]=0
        self.last=t[-1]
        self.total+=len(y)
        self.raw.extend(y)
        out=np.full_like(y,np.nan)
        for i,ch in enumerate(y.T):
            good=np.isfinite(ch)
            self.lost[i]+=len(ch)-good.sum()
            if not good.all():
                self.state[i]=None
                self.after_reset[i]=0
                continue
            if self.state[i] is None: self.state[i]=ZI*ch[0]
            out[:,i],self.state[i]=signal.sosfilt(SOS,ch,zi=self.state[i])
            # Hide the first second following a reset, including initial settling.
            out[:max(0,FS-self.after_reset[i]),i]=np.nan
            self.after_reset[i]+=len(ch)
        self.filt.extend(out)
        return out
