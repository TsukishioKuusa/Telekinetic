"""Aggregate-only 30 s verification on the live local inlet."""
import pylsl, socket, json, sys
from pathlib import Path
from datetime import datetime
from eeg_quality import *

def compare(source):
    streams=pylsl.resolve_bypred(f"source_id='{source}' and type='EEG'",timeout=8)
    local=socket.gethostname().lower().split('.')[0]
    chosen=next(s for s in streams if s.type()=='EEG' and s.hostname().lower().split('.')[0]==local)
    inlet=pylsl.StreamInlet(chosen,max_chunklen=12)
    info=inlet.info(timeout=4)
    c=info.desc().child('channels').first_child()
    for name in NAMES:
        assert c.child_value('label')==name
        c=c.next_sibling()
    d=Processor()
    raw,filtered=[],[]
    while d.total < 32*FS:
        v,t=inlet.pull_chunk(timeout=4,max_samples=12)
        if not t: raise RuntimeError('Mất EEG')
        y=np.array(v)[:,:4]
        z=d.add(y,t)
        raw.extend(y)
        filtered.extend(z)
    inlet.close_stream()
    a,b=np.array(raw)[-30*FS:],np.array(filtered)[-30*FS:]
    result=[]
    for index in range(4):
        x,y=a[:,index],b[:,index]
        valid=np.isfinite(x)&np.isfinite(y)
        def band(v):
            u=v.copy()
            u[~valid]=np.nan
            windows=u.reshape(-1,FS)
            clean=windows[np.isfinite(windows).all(1)]
            if not len(clean): return None
            p=signal.periodogram(clean,fs=FS,axis=-1,window='hann')[1]
            return round(float(np.median(np.sqrt(p[:,49:52].sum(1)))),3)
        def std(v):
            return round(float(v.std()),2) if len(v) else None
        result.append(dict(channel=NAMES[index],raw_std=std(x[np.isfinite(x)]),paired_raw_std=std(x[valid]),filtered_std=std(y[valid]),
             raw50=band(x),filtered50=band(y),near=int(np.sum(abs(x)>=990)),clip=int(np.sum((x<=-1000)|(x>=999.51))),
             missing=int(np.isnan(x).sum()),paired=int(valid.sum()),
             flat_1s=int((np.std(x.reshape(-1,FS),axis=1)<1).sum())))
    stats=dict(timestamp=datetime.now().isoformat(),samples_per_channel=len(a),lsl_gaps_including_warmup=d.gaps,channels=result)
    print(json.dumps(stats),flush=True)
    path=Path(__file__).with_name('Muse_QC_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.json')
    path.write_text(json.dumps(stats,indent=2),encoding='utf8')
if __name__=='__main__':
    compare(sys.argv[1])
