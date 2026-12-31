import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from eeg_quality import *
from start_lsl import AlignedMuse
from unittest.mock import patch
from muselsl.muse import Muse

d=Processor()
t=np.arange(256*9)/256
X=np.repeat((20*np.sin(2*np.pi*10*t)+150*np.sin(2*np.pi*50*t))[:,None],4,axis=1)
for j in range(0,len(X),12):d.add(X[j:j+12],t[j:j+12])
a,b=np.array(d.raw),np.array(d.filt)
stats,psd=quality(a,b)
print('rms50',stats[0]['line'],'gain10',np.sqrt(psd[0,1,10]/psd[0,0,10]))
assert stats[0]['line'][1]<1 and .95<np.sqrt(psd[0,1,10]/psd[0,0,10])<1.05
assert stats[0]['level']==2
a[10,0]=-1000;a[21,0]=993;a[500:850,1]=0;a[0:12,2]=np.nan
s,_=quality(a,b)
assert s[0]['near']==2 and s[0]['clip']==1 and s[1]['flat'] and s[2]['missing']==12
d.add(X[:12],(np.arange(12)+len(X)+12)/256)
assert d.gaps==1 and all(d.lost==12) and np.isnan(np.array(d.filt)[-24:]).all()
out=[]
m=AlignedMuse('test',callback_eeg=lambda a,t:out.append((a,t)))
with patch.object(Muse,'start'):m.start()
for j,seq in enumerate([65534,65535,0,1,3,4,5]):
    for c in [3,2,0,1]:
        if seq==65535 and c==2:continue
        m.accept(seq,c,np.full(12,seq),j*12/256)
assert len(out)==8 and np.isnan(out[1][0][2]).all() and np.isnan(out[4][0]).all()
assert m.lost.tolist()==[1,1,2,1]
def packets(aux, handles):
    """Raw Bluetooth packets through the handler; returns the published blocks and the headband."""
    got=[]
    h=AlignedMuse('test',callback_eeg=lambda a,t:got.append(a),time_func=lambda:now[0])
    h.aux=aux;now=[0.0]
    with patch.object(Muse,'start'):h.start()
    for seq in range(40):
        now[0]=seq*12/256
        for handle in handles:h._handle_eeg(handle,seq.to_bytes(2,'big')+bytes([handle+seq])*18)
    return got,h
four=[41,38,32,35]
got,h=packets(False,four);assert len(got)==40 and all(np.isnan(x[4]).all() for x in got)
got,h=packets(True,four);assert len(got)==40 and 'KHÔNG' in h.aux_report()
for handle in (44,47):  # the extra input arrives last, also under an unexpected handle
    got,h=packets(True,four+[handle])
    assert len(got)>=38 and sum(np.isfinite(x).all() for x in got)>=38 and 'CÓ dữ liệu' in h.aux_report()
got,h=packets(False,four+[47]);assert all(np.isnan(x[4]).all() for x in got)
assert 'chưa kết luận' in packets(True,[])[1].aux_report()
print('PASS partial, whole packet loss, rollover, clipping, flatline, filtering')
from lsl_live import Window, pg, pylsl,QtCore
class Fake:
    error=None
    first=pylsl.local_clock()
    latest=(1280,first,first,a,b,(s,psd),np.array([0,0,12,0]),1)
    def start(self):pass
    def join(self,*a):pass
    stop=__import__('threading').Event()
app=pg.mkQApp('test')
w=Window(Fake())
w.show()
app.processEvents()
w.tick()
w.toggle()
w.tick()
w.pause()
w.reset()
app.processEvents()
assert len(w.lines[0].getData()[0])==1280 and len(w.spectra[0][0].getData()[0])==66

w.close()
print('GUI PASS')
