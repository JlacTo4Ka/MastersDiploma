"""Линейная модель нагрева. Физические величины в СИ, матрица A безразмерная."""
import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import splu

L, K, RHO, C = 0.01, 0.5, 1000., 1000.
T0, Q = 293.15, 20000.
A_DIFF = K/(RHO*C)
TIME, TEMP = L**2/A_DIFF, Q*L/K
END, STEP = 120, 5
X = np.array([.001, .003, .002])  # первые два канала рабочие, последний контрольный
KNOTS = np.arange(0, END+1, STEP)
N = len(KNOTS)-1
SEC = np.arange(END, dtype=float)
D = np.diff(np.eye(N+1)[:, 1:], axis=0) / np.sqrt(STEP/TIME)


def pulse(t, center, halfwidth, height):
    """Косинусный импульс с компактным носителем (Вт/м²)."""
    s = np.clip((np.asarray(t)-center)/halfwidth, -1., 1.)
    return height * (1 + np.cos(np.pi*s))/2


def reference(t):
    return pulse(t,33,26,20000.) + pulse(t,77,14,9000.)


def calibration(t):
    return pulse(t,46,22,16000.)


def forward(flux=reference, nx=200, per_second=40):
    """Конечные объёмы на узлах с полуячейками у стенок, Кранк — Николсон.

    Входной поток задан в Вт/м². Возвращаются средние за секунду температуры
    в К (датчики по строкам), конечный профиль и невязка баланса в Дж/м².
    """
    dx, dt = L/nx, 1./per_second
    idx = np.rint(X/dx).astype(int)
    if not np.allclose(idx*dx, X):
        raise ValueError('Датчики должны попадать в узлы сетки')
    t = np.arange(END*per_second+1)*dt
    q = np.asarray(flux(t))
    lap = diags([np.ones(nx), -2.*np.ones(nx+1), np.ones(nx)],
                [-1,0,1], format='lil')
    lap[0,1] = lap[-1,-2] = 2.
    term = lap.tocsc() * (dt*A_DIFF/(2*dx**2))
    unit = eye(nx+1, format='csc')
    left, right = splu(unit-term), (unit+term).tocsr()
    v = np.zeros(nx+1)  # T - T0
    trace = np.zeros((len(X), len(t)))
    for k in range(len(t)-1):
        rhs = right @ v
        rhs[0] += dt*(q[k] + q[k+1])/(RHO*C*dx)
        v = left.solve(rhs)
        trace[:,k+1] = v[idx]
    avg = (trace[:,:-1]+trace[:,1:])/2.
    data = avg.reshape(len(X), END, per_second).mean(axis=2)
    defect = RHO*C*np.trapezoid(v, dx=dx) - np.trapezoid(q, dx=dt)
    return data+T0, v+T0, defect


def matrix(modes=800):
    """Отклик на линейные шляпочные функции с точным усреднением по времени.

    Поток и температура нормированы на Q и TEMP, время на TIME.
    B(t) — интеграл температурного отклика на единичный линейный рост.
    Разности B дают средние за секунду. Вторые разности по сдвигу дают
    кусочно-линейные базисные функции с нулевым начальным значением.
    Порядок строк: 120 наблюдений каждого датчика подряд.
    """
    tau = np.arange(END+1)/TIME
    k = np.arange(1,modes+1)
    mu = (np.pi*k[:,None])**2
    integ = tau**2/(2*mu)-tau/mu**2-np.expm1(-mu*tau)/mu**3
    cosines = np.cos(np.pi*(X[:,None]/L)*k)
    B = tau**3/6 + 2*cosines @ integ
    ramp = np.diff(B,axis=1) * TIME
    def shifted(starts):
        j = SEC[:,None].astype(int)-starts
        return np.where(j>=0,ramp[:,np.maximum(j,0)],0.)
    center = KNOTS[1:]
    hats = (shifted(center-STEP)-2*shifted(center)+shifted(center+STEP))/(STEP/TIME)
    return hats.reshape(-1,N)


def masks():
    """Индексы доступных измерений. Контрольная термопара не включается."""
    near, far = np.arange(END), np.arange(END, 2*END)
    both = np.r_[near,far]
    valid = (both%END<69) | (both%END>=84)
    return {'both':both, 'near':near, 'far':far, 'gap':both[valid]}


def solve(A,b,alpha):
    """МНК по СВД расширенной системы. Столбцы b — разные записи."""
    if not alpha:
        return np.linalg.lstsq(A,b,rcond=None)[0]
    aug = np.vstack([A, np.sqrt(alpha)*D])
    zeros = np.zeros((N,)+b.shape[1:])
    return np.linalg.lstsq(aug,np.concatenate([b, zeros]),rcond=None)[0]


def interpolate(p,t):
    """Коэффициенты в столбцах. Возвращает q(t) в Вт/м²."""
    basis = np.column_stack([np.interp(t,KNOTS,h) for h in np.eye(N+1)[1:]])
    return Q*basis @ p
