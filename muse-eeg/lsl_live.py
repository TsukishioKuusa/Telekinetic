"""Five-second EEG and PSD monitor for the local MuseLSL outlet."""
import sys, threading, json, socket
from collections import deque
import numpy as np
import pylsl
from PyQt6 import QtCore, QtWidgets
import pyqtgraph as pg
from eeg_quality import Processor, quality, NAMES, FS, N

class Feed(threading.Thread):
    def __init__(self,source):
        super().__init__(daemon=True)
        self.source=source
        self.stop=threading.Event()
        self.latest=self.error=None
        self.first=None
        self.dsp=Processor()

    def run(self):
        inlet=None
        try:
            streams=pylsl.resolve_bypred(f"source_id='{self.source}' and type='EEG'",timeout=12)
            matches=[s for s in streams if s.type()=='EEG' and s.nominal_srate()==FS and s.hostname().lower().split('.')[0]==socket.gethostname().lower().split('.')[0]]
            if len(matches)!=1: raise RuntimeError(f'Tìm thấy {len(matches)} luồng EEG của Muse 2.')
            inlet=pylsl.StreamInlet(matches[0],max_buflen=6,max_chunklen=12)
            info=inlet.info(timeout=5)
            c=info.desc().child('channels').first_child()
            names=[]
            for _ in range(info.channel_count()):
                names.append(c.child_value('label'))
                c=c.next_sibling()
            idx=[names.index(x) for x in NAMES]
            report=None
            updated=0
            while not self.stop.is_set():
                values,t=inlet.pull_chunk(timeout=.12,max_samples=12)
                if not t: continue
                now=pylsl.local_clock()
                if self.first is None: self.first=now
                d=self.dsp
                d.add(np.asarray(values)[:,idx],t)
                raw,z=np.asarray(d.raw),np.asarray(d.filt)
                if len(raw)>=FS and now-updated>=.5:
                    report=quality(raw,z)
                    updated=now
                self.latest=(d.total,now,t[-1],raw,z,report,d.lost.copy(),d.gaps)
        except Exception as exc:
            self.error=str(exc)
        finally:
            if inlet: inlet.close_stream()

class Graph(pg.GraphicsLayoutWidget):
    pending=None
    def paintEvent(self,event):
        super().paintEvent(event)
        if self.pending:
            self.frames.append((*self.pending,pylsl.local_clock()))
            self.pending=None

class Window(QtWidgets.QWidget):
    def __init__(self,rx):
        super().__init__()
        self.setWindowTitle('MuseLSL  |  Muse 2  ·  EEG và chất lượng tín hiệu')
        self.resize(1230,710)
        self.setStyleSheet("QWidget{background:#fff;color:#16334b;font:10pt 'Segoe UI'} QPushButton{background:#def2ed;color:#006858;padding:6px 12px;border-radius:5px}")
        layout=QtWidgets.QVBoxLayout(self)
        head=QtWidgets.QHBoxLayout()
        layout.addLayout(head)
        title=QtWidgets.QLabel('Muse 2    /    EEG   ·   5 giây')
        title.setStyleSheet("font:bold 15pt 'Segoe UI'")
        head.addWidget(title)
        head.addStretch()
        self.filtered=True
        self.frozen=False
        self.last=self.snap=self.old_report=None
        self.buttons=[]
        for slot in (self.toggle,self.pause,self.reset):
            b=QtWidgets.QPushButton()
            b.clicked.connect(slot)
            self.buttons.append(b)
            head.addWidget(b)
        self.caption()
        self.status=QtWidgets.QLabel('Đang chờ MuseLSL…')
        layout.addWidget(self.status)
        self.graph=Graph()
        self.graph.frames=deque(maxlen=8000)
        layout.addWidget(self.graph)
        self.lines,self.plots,self.spectra,self.cards=[],[],[],[]
        self.ranges=[50]*4
        self.graph.addLabel('DẠNG SÓNG  /  µV',row=0,col=0)
        self.graph.addLabel('PSD · <span style="color:#768698">Thô</span> / <span style="color:#007b76">Đã lọc</span> · dB/Hz (µV²)',row=0,col=1)
        self.graph.addLabel('CHẤT LƯỢNG THÔ',row=0,col=2)
        for i,(name,color) in enumerate(zip(NAMES,['#008478','#2765b5','#99478e','#bf5818'])):
            p=self.graph.addPlot(row=i+1,col=0)
            p.hideButtons()
            p.setMenuEnabled(False)
            p.setLimits(xMin=-5,xMax=0,minXRange=.1,maxXRange=5)
            p.setRange(xRange=(-5,0),yRange=(-50,50),padding=0)
            p.setMouseEnabled(x=True,y=False)
            p.setLabel('left',name,color=color)
            p.getAxis('left').setWidth(68)
            if i:p.setXLink(self.plots[0])
            if i<3:p.hideAxis('bottom')
            else:p.setLabel('bottom','Thời gian (s)')
            p.showGrid(x=True,y=True,alpha=.2)
            self.plots.append(p)
            self.lines.append(p.plot(pen=pg.mkPen(color,width=1),connect='finite'))
            s=self.graph.addPlot(row=i+1,col=1)
            s.hideButtons()
            s.setMenuEnabled(False)
            s.setMouseEnabled(x=False,y=False)
            s.setRange(xRange=(0,65),yRange=(-35,62),padding=0)
            s.showGrid(x=True,y=True,alpha=.18)
            if i<3:s.hideAxis('bottom')
            else:s.setLabel('bottom','Tần số (Hz)')
            s.addLine(x=50,pen=pg.mkPen('#e49a48',style=QtCore.Qt.PenStyle.DashLine))
            self.spectra.append([s.plot(pen=pg.mkPen(c,width=1.4),connect='finite') for c in ['#95a3b6','#008478']])
            card=self.graph.addLabel('Đang đo…',row=i+1,col=2,justify='left')
            card.setFixedWidth(214)
            self.cards.append(card)
        self.graph.ci.layout.setColumnStretchFactor(0,6)
        self.graph.ci.layout.setColumnStretchFactor(1,4)
        layout.addWidget(QtWidgets.QLabel('50 Hz: RMS 49–51 Hz trước → sau lọc (µV)    ·    Sát biên: |µV| ≥ 990    ·    Phẳng: độ lệch chuẩn < 1 µV / 1 s'))
        self.rx=rx
        self.rx.start()
        self.timer=QtCore.QTimer(self)
        self.timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(10)
        self.updated=self.start=pylsl.local_clock()
        self.saved=False

    def caption(self):
        for b,key,text in zip(self.buttons,['F','Space','R'],['Lọc 1–40 Hz' if self.filtered else 'Thô','Tiếp tục' if self.frozen else 'Dừng hình','Đặt lại']):
            b.setText(key+'  ·  '+text)
            b.setShortcut(key)
    def pause(self):
        self.frozen=not self.frozen
        self.caption()
    def toggle(self):
        self.filtered=not self.filtered
        self.last=None
        self.caption()
    def reset(self):
        self.plots[0].setXRange(-5,0,padding=0)
    def tick(self):
        now=pylsl.local_clock()
        if self.rx.error or (self.rx.latest is not None and now-self.rx.latest[1]>1):
            self.status.setText(self.rx.error or 'Mất tín hiệu EEG · Dữ liệu cũ')
            if self.old_report is not None:
                for c in self.cards:c.setText('Mất tín hiệu',color='#a83230')
                self.old_report=None
            return
        if not self.frozen:self.snap=self.rx.latest
        if self.snap is None:
            if now-self.start>15:self.status.setText('Chưa nhận được EEG. Kiểm tra cửa sổ MuseLSL.')
            return
        n,received,stamp,raw,filtered,report,lost,gaps=self.snap
        if n==self.last:return
        self.last=n
        x=(np.arange(len(raw))-len(raw)+1)/FS
        z=filtered if self.filtered else raw
        for i,line in enumerate(self.lines):
            line.setData(x,z[:,i])
            peak=np.max(np.abs(z[np.isfinite(z[:,i]),i]),initial=0)
            r=next((s for s in (10,20,40,60,100,200,500,1100,2200) if peak<s),3500)
            if r!=self.ranges[i]:
                self.plots[i].setYRange(-r,r,padding=0)
                self.ranges[i]=r
        if report is not None and self.old_report is not report:
            self.old_report=report
            stats,psd=report
            for i,q in enumerate(stats):
                for j,line in enumerate(self.spectra[i]):
                    line.setData(np.arange(66),10*np.log10(np.maximum(psd[i,j,:66],1e-9)))
                color=['#007660','#996000','#b33935'][q['level']]
                a,b=q['line']
                self.cards[i].setText(f"<b style='color:{color}'>{q['name']} · {q['label']}</b><br>50 Hz: {a:.1f} → {b:.1f}<br>Chạm / sát biên: {q['clip']} / {q['near']}<br>Phẳng: {'Có' if q['flat'] else 'Không'} · Thiếu: {q['missing']}",color='#314c62')
        if not self.frozen:self.graph.pending=(received,stamp)
        if now-self.updated>.5 and len(self.graph.frames)>2:
            self.updated=now
            a,t,b=np.asarray(list(self.graph.frames)[-44:]).T
            self.status.setText(f'256 Hz   ·   {(len(b)-1)/(b[-1]-b[0]):.1f} FPS   ·   LSL → vẽ {np.median(b-a)*1000:.0f} ms   ·   Thiếu từ đầu (mẫu/kênh): {lost.tolist()}   ·   Gián đoạn LSL: {gaps}')
        if not self.saved and now-self.rx.first>=30 and len(self.graph.frames)>2:
            a,t,b=np.asarray(self.graph.frames).T
            print(json.dumps(dict(rows=n,hz=(n-12)/(received-self.rx.first),fps=(len(b)-1)/(b[-1]-b[0]),
                receive_ms=np.percentile((b-a)*1000,[50,95,100]).tolist(),over100=int(sum(np.diff(b)>.1)),lost=lost.tolist())),flush=True)
            self.saved=True
    def closeEvent(self,e):
        self.rx.stop.set()
        self.rx.join(.5)
        super().closeEvent(e)

if __name__=='__main__':
    app=pg.mkQApp("MuseLSL")
    pg.setConfigOptions(background="w",foreground="#39536c",antialias=False)
    window=Window(Feed(sys.argv[1]))
    window.show()
    app.exec()
