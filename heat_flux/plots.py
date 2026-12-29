"""Графики воспроизводятся по таблицам CSV. Запуск отдельно: python plots.py"""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

NAVY, ORANGE, GREEN, INK = '#164F81', '#B74018', '#0C725C', '#21262F'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,
                     'legend.fontsize':9.8,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':.8,'axes.edgecolor':INK,'text.color':INK,
                     'axes.labelcolor':INK,'axes.axisbelow':True,'legend.frameon':False})


def axis(ax, xlabel, ylabel):
    ax.grid(color='#D7DDE1',linewidth=.65,linestyle=':')
    ax.set(xlabel=xlabel,ylabel=ylabel)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'.replace('.',',')))


def save(fig,out,name):
    fig.tight_layout(pad=.45)
    fig.savefig(out/name,dpi=300,facecolor='white')
    plt.close(fig)


def draw(out):
    def read(name):
        return np.genfromtxt(out/(name+'.csv'),names=True,delimiter=',')
    t=read('temperatures')
    p=read('profiles')
    knots=read('knots')
    fig,(ax,ay)=plt.subplots(2,1,figsize=(6.9,4.45),sharex=True, height_ratios=[1,1.55])
    ax.plot(p['time_s'],p['reference_W_m2']/1000,color=INK,lw=2)
    ax.scatter([33,77],[20,9],color=ORANGE,s=24,zorder=4)
    ax.text(40,18,'33 с',color=ORANGE)
    ax.text(82,10,'77 с',color=ORANGE)
    ax.set(ylim=(-1,23),yticks=[0,10,20])
    axis(ax,'','Поток, кВт/м²')
    for key,lab,col,ls in [('T_1mm_K','1 мм',NAVY,'-'),('T_2mm_check_K','2 мм, контроль',GREEN,'-.'),
                            ('T_3mm_K','3 мм',ORANGE,'--')]:
        ay.plot(t['start_s']+.5,t[key],lw=2,label=lab,color=col,ls=ls)
    axis(ay,'Время, с','Температура, К')
    ay.legend(loc='upper right',ncol=3,columnspacing=1.5)
    ay.set(xlim=(0,120),ylim=(286,432),yticks=[300,325,350,375,400],xticks=np.arange(0,121,15))
    save(fig,out,'01_heating.png')

    fig,(ax,ay)=plt.subplots(2,1,figsize=(6.9,4.35),sharex=True,height_ratios=[1.7,1])
    time=p['time_s']
    k='both_tikhonov_W_m2'
    ax.plot(time,p['reference_W_m2']/1000,color=INK,label='Заданный поток',lw=2.4)
    ax.plot(knots['time_s'],knots[k]/1000,'o--',color=ORANGE,label='Восстановление',ms=3.5,lw=1.5)
    ax.legend(loc='upper right')
    axis(ax,'','Поток, кВт/м²')
    ax.set(ylim=(-1.5,22))
    ay.axhline(0,color=INK,lw=.85)
    ay.plot(time,(p[k]-p['reference_W_m2'])/1000,color=NAVY,lw=1.7)
    axis(ay,'Время, с','Ошибка, кВт/м²')
    ay.set(xlim=(0,120),xticks=np.arange(0,121,15))
    save(fig,out,'02_recovery.png')

    fig,ax=plt.subplots(figsize=(6.9,3.4))
    with open(out/'summary.csv',encoding='utf-8') as fp:
        r=list(csv.DictReader(fp))
    for j,lab,col,mark in [(0,'МНК',NAVY,'o'),(1,'МНК с регуляризацией',ORANGE,'s')]:
        sub=r[j::2]
        y=np.arange(4)[::-1]+(.14 if j==0 else -.14)
        lo,mid,hi=np.array([[float(d[k]) for d in sub]
                           for k in ['p05_pct','median_pct','p95_pct']])
        ax.errorbar(mid,y,xerr=np.stack((mid-lo,hi-mid)),fmt=mark,color=col,
                    ms=5,capsize=4,lw=1.65,label=lab)
    ax.set_xscale('log')
    ax.set_xticks([1.5,2,3,4,6,8,12,16],labels=['1,5','2','3','4','6','8','12','16'])
    ax.set_yticks([3,2,1,0],labels=['1 и 3 мм','1 мм','3 мм','Пропуск 15 с'])
    ax.set(ylim=(-.5,3.95),xlim=(1.25,17.7),xlabel='Относительная ошибка потока, % (логарифмическая шкала)')
    ax.grid(color='#D7DDE1',linewidth=.8,linestyle=':')
    ax.legend(loc='upper right',ncol=2)
    ax.minorticks_off()
    save(fig,out,'03_scatter.png')

    fig,ax=plt.subplots(figsize=(6.9,3.65))
    ax.axvspan(69,84,color='#E5EAF0')
    ax.text(76.5,10.6,'Пропуск данных',ha='center',color=INK,fontsize=10.3)
    ax.plot(time,p['reference_W_m2']/1000,lw=2.3,color=INK,label='Эталон')
    for key,ls,col,text in [('both','o--',NAVY,'Все данные'),('gap','s-.',ORANGE,'С пропуском')]:
        ax.plot(knots['time_s'],knots[key+'_tikhonov_W_m2']/1000,ls,color=col,lw=1.5,
                label=text,ms=4)
    ax.set(xlim=(60,95),ylim=(-.7,13),xticks=np.arange(60,96,5),yticks=[0,2,4,6,8,10])
    axis(ax,'Время, с','Поток, кВт/м²')
    ax.legend(ncol=3,loc='upper center')
    save(fig,out,'04_gap.png')


if __name__=='__main__':
    draw(Path(__file__).resolve().parent/'results')
