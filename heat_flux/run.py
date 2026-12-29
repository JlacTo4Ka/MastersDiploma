"""Воспроизведение расчёта. Запуск из папки проекта: python run.py"""
from pathlib import Path
import csv
import json
import os
for flag in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[flag]='1'
import numpy as np
from scipy.sparse.linalg import cg
from model import (T0, X, Q, N, END, SEC, TEMP, KNOTS, D, reference, calibration,
                   forward, matrix, interpolate, masks, solve)

OUT = Path(__file__).resolve().parent / 'results'
SIGMA, REPEATS, CAL_REPEATS = 0.2, 100, 30
SEED, CAL_SEED = 20261227, 20261226
GRID = np.linspace(0,END,END*20+1)
ALPHAS = np.logspace(-10,-1,37)


def write(name, headers, rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def errors(q, target):
    ref = target(GRID)
    return 100*np.sqrt(np.trapezoid((q-ref[:,None])**2,GRID,axis=0)
                       /np.trapezoid(ref**2,GRID))


def observations(data, repeats, seed):
    noise=np.random.default_rng(seed).normal(0,SIGMA,(2*END,repeats))
    return (data[:2].reshape(-1,1)+noise-T0)/TEMP


def tune(A):
    clean=forward(calibration)[0]
    Y=observations(clean,CAL_REPEATS,CAL_SEED)
    losses=[]
    for alpha in ALPHAS:
        p=solve(A[:2*END],Y,alpha)
        losses.append(np.mean(errors(interpolate(p,GRID),calibration)))
    write('calibration.csv',['alpha','mean_error_pct'],zip(ALPHAS,losses))
    return float(ALPHAS[np.argmin(losses)])


def main():
    OUT.mkdir(exist_ok=True)
    A=matrix()
    alpha=tune(A)
    stats={'alpha':alpha, 'sigma_K':SIGMA, 'repeats':REPEATS}
    # Сеточная проверка по всем трём каналам.
    meshes=[(50,10),(100,20),(200,40),(400,80)]
    simu=[forward(reference,*m) for m in meshes]
    data, final, defect = simu[2]
    stats['mesh_change_K']=[float(np.max(abs(s[0]-u[0]))) for s,u in zip(simu,simu[1:])]
    stats['energy_defect_J_m2']=float(defect)
    stats['end_mean_K']=float(np.trapezoid(final,dx=1/(len(final)-1)))
    stats['clean_max_K']=data.max(axis=1).tolist()
    stats['max_time_s']=(SEC[data.argmax(axis=1)]+.5).tolist()
    stats['modal_change_K']=float(TEMP*np.max(np.sum(abs(matrix(1600)-A),axis=1)))
    # Отдельная проверка программы на представимом сигнале без погрешности данных.
    p0=reference(KNOTS[1:])/Q
    Awork=A[:2*END]
    # Подаём один кусочно-линейный сигнал в оба прямых решателя.
    v=reference(KNOTS)
    test_data=forward(lambda t:np.interp(t,KNOTS,v))[0]
    stats['two_solvers_K']=float(np.max(abs(test_data.ravel()-(T0+TEMP*(A@p0)))))
    stats['algebra_error']=float(np.linalg.norm(solve(Awork,Awork@p0,0)-p0)/np.linalg.norm(p0))
    # Два профиля различаются только ростом на 10 кВт/м² после 115-й секунды.
    prefix=np.tile(SEC<115,2)
    change=Awork[:,-1]*TEMP*10000./Q
    stats['prefix_rank']=int(np.linalg.matrix_rank(Awork[prefix]))
    stats['prefix_max_change_K']=float(np.max(abs(change[prefix])))
    stats['last_K']=change[[END-1,2*END-1]].tolist()
    write('last_interval.csv',['center_s','change_1mm_K','change_3mm_K'],
          zip(SEC+.5,change[:END],change[END:]))
    Y=observations(data,REPEATS,SEED)
    np.savez_compressed(OUT/'observations.npz',start_s=SEC,stop_s=SEC+1,
                         sensor_m=X[:2],temperature_K=(T0+TEMP*Y).T.reshape(REPEATS,2,END),
                         gap_keep=(SEC<69)|(SEC>=84))
    write('temperatures.csv',['start_s','stop_s','T_1mm_K','T_3mm_K','T_2mm_check_K',
          'T_1mm_noisy_001_K','T_3mm_noisy_001_K','gap_keep'],
          zip(SEC,SEC+1,*data,T0+TEMP*Y[:END,0],T0+TEMP*Y[END:,0],
              ((SEC<69)|(SEC>=84)).astype(int)))
    cases=masks()
    samples, summary, profiles, params=[],[],[GRID,reference(GRID)],[KNOTS,reference(KNOTS)]
    names=['time_s','reference_W_m2']
    pclean=solve(Awork,(data[:2].reshape(-1)-T0)/TEMP,0.)
    stats['noiseless_ols_pct']=float(errors(interpolate(pclean[:,None],GRID),reference)[0])
    stats['input_energy_J_m2']=float(np.trapezoid(reference(GRID),GRID))
    stats["wins"]={}
    for case,rows in cases.items():
        M, b=A[rows],Y[rows]
        for method,reg in [('ols',0.),('tikhonov',alpha)]:
            P=solve(M,b,reg)
            q=interpolate(P,GRID)
            fit=TEMP*np.sqrt(np.mean((M@P-b)**2,axis=0))
            holdout=np.sqrt(np.mean((T0+TEMP*A[2*END:]@P-data[2,:,None])**2,axis=0))
            err=errors(q,reference)
            if not reg:
                unreg_error=err.copy()
            else:
                stats["wins"][case]=int(np.sum(err<unreg_error))
            energy=np.trapezoid(q,GRID,axis=0)/1000
            peaks=q.max(axis=0)/1000
            times=GRID[q.argmax(axis=0)]
            late=(GRID>=63)&(GRID<=91)
            second=q[late].max(axis=0)/1000
            for i in range(REPEATS):
                samples.append([case,method,i+1,err[i],peaks[i],times[i],energy[i],fit[i],
                                holdout[i],second[i]])
            summary.append([case,method,len(rows),reg,np.linalg.cond(M),np.mean(err),
                          np.std(err,ddof=1),*np.percentile(err,[5,50,95]),np.mean(fit),
                          np.mean(holdout),np.mean(abs(energy-646)),np.mean(second)])
            names.append(case+'_'+method+'_W_m2')
            profiles.append(q[:,0])
            params.append(Q*np.r_[0,P[:,0]])
            if case=='both' and reg:
                normal=M.T@M+reg*D.T@D
                rhs=M.T@b[:,0]
                # Независимая проверка первой реализации методом сопряжённых градиентов.
                pcg,info=cg(normal,rhs,rtol=1e-12,atol=0,maxiter=500)
                assert info==0
                stats['cg_relative_diff']=float(np.linalg.norm(pcg-P[:,0])/np.linalg.norm(P[:,0]))
                stats['gradient_norm']=float(np.linalg.norm(normal@P[:,0]-rhs))
                stats['negative_min_kW_m2']=float(q[:,0].min()/1000)
                stats['negatives_runs']=int(np.count_nonzero(np.min(q,axis=0)<0))
                write('check_sensor.csv',['center_s','clean_K','predicted_001_K'],
                      zip(SEC+.5,data[2],T0+TEMP*A[2*END:]@P[:,0]))
    write('runs.csv',['case','method','run','error_pct','peak_kW_m2','peak_s',
                       'energy_kJ_m2','fit_rmse_K','check_rmse_K','second_peak_kW_m2'],samples)
    write('summary.csv',['case','method','n','alpha','cond_A','mean_pct','sd_pct',
                 'p05_pct','median_pct','p95_pct','mean_fit_K','mean_check_K',
                 'mean_abs_energy_error_kJ_m2','mean_second_peak_kW_m2'],summary)
    write('profiles.csv',names,zip(*profiles))
    write('knots.csv',names,zip(*params))
    (OUT/'checks.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print(json.dumps(stats,indent=2))
    print((OUT/'summary.csv').read_text(encoding='utf-8'))
    from plots import draw
    draw(OUT)


if __name__=='__main__':
    main()
