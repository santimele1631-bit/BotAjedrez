"""Motor de ajedrez: reglas, evaluación (tablas + red neuronal) y búsqueda.

Todo lo pesado va compilado con numba. El tablero es 0x88: casilla = fila*16 + columna.
Piezas: blancas 1-6 (P N B R Q K), negras 9-14 (el bit 8 es el color).
Jugada (int): origen | destino<<7 | promoción<<14 | tipo<<17  (tipo: 1 al paso, 2 enroque, 3 peón doble)
"""
import os
import random
import threading
from collections import namedtuple

import numba
import numpy as np
from numba import njit, types

ESCALA = 200.0    # centipeones por unidad de salida de la red
INF, MATE = 32000, 31000
MAXPLY = 100
MAXHIST = 2048
AQUI = os.path.dirname(os.path.abspath(__file__))
RED = os.environ.get("AJEDREZ_RED") or os.path.join(AQUI, "red.npz")


def neuronas(ruta):
    """Neuronas ocultas por bando de una red guardada."""
    with np.load(ruta) as d:
        return len(d["b1"])


# El tamaño queda fijo al compilar (así es rápido), de modo que cada proceso usa uno solo: el de RED.
H = neuronas(RED) if os.path.exists(RED) else 32
# numba no mira H al buscar en su caché: cada tamaño necesita su propia carpeta
numba.config.CACHE_DIR = os.path.join(os.environ.get("NUMBA_CACHE_DIR") or os.path.join(AQUI, "__pycache__"), f"h{H}")
INICIAL = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# Índices del vector de estado
TURNO, ENROQUE, PASO, RELOJ, SP, HASH, MG, EG, FASE, NODOS, LIMITE, PARAR, USARED = range(13)
REY, NUM = 13, 15   # dos huecos cada uno (blancas, negras)

TT = 17            # máscara de la tabla de transposición

# Todo el estado vive en dos arrays (enteros y flotantes): pasar pocos arrays a cada
# función compilada es mucho más rápido. Aquí empieza cada bloque.
BD, PL, PX, UNDO = 32, 160, 192, 320
HK = UNDO + 10 * MAXHIST
KIL = HK + MAXHIST
HIS = KIL + 2 * MAXPLY
MV = HIS + 2 * 128 * 128
SC = MV + 256 * MAXPLY
TTB = SC + 256 * MAXPLY          # parejas (clave, datos)
W1, B1, W2, B2 = 0, 768 * H, 769 * H, 771 * H
ACC = 772 * H                    # capa oculta por nivel y perspectiva

Motor = namedtuple("Motor", "m f")
# Las funciones recursivas declaran sus tipos: sin eso, numba las carga mal desde la caché
_M = types.NamedTuple((types.int64[::1], types.float32[::1]), Motor)
_I = types.int64

# ---------------------------------------------------------------- tablas PeSTO
_MGV = [82, 337, 365, 477, 1025, 0]
_EGV = [94, 281, 297, 512, 936, 0]
_MGP = [
 [0,0,0,0,0,0,0,0, 98,134,61,95,68,126,34,-11, -6,7,26,31,65,56,25,-20, -14,13,6,21,23,12,17,-23,
  -27,-2,-5,12,17,6,10,-25, -26,-4,-4,-10,3,3,33,-12, -35,-1,-20,-23,-15,24,38,-22, 0,0,0,0,0,0,0,0],
 [-167,-89,-34,-49,61,-97,-15,-107, -73,-41,72,36,23,62,7,-17, -47,60,37,65,84,129,73,44, -9,17,19,53,37,69,18,22,
  -13,4,16,13,28,19,21,-8, -23,-9,12,10,19,17,25,-16, -29,-53,-12,-3,-1,18,-14,-19, -105,-21,-58,-33,-17,-28,-19,-23],
 [-29,4,-82,-37,-25,-42,7,-8, -26,16,-18,-13,30,59,18,-47, -16,37,43,40,35,50,37,-2, -4,5,19,50,37,37,7,-2,
  -6,13,13,26,34,12,10,4, 0,15,15,15,14,27,18,10, 4,15,16,0,7,21,33,1, -33,-3,-14,-21,-13,-12,-39,-21],
 [32,42,32,51,63,9,31,43, 27,32,58,62,80,67,26,44, -5,19,26,36,17,45,61,16, -24,-11,7,26,24,35,-8,-20,
  -36,-26,-12,-1,9,-7,6,-23, -45,-25,-16,-17,3,0,-5,-33, -44,-16,-20,-9,-1,11,-6,-71, -19,-13,1,17,16,7,-37,-26],
 [-28,0,29,12,59,44,43,45, -24,-39,-5,1,-16,57,28,54, -13,-17,7,8,29,56,47,57, -27,-27,-16,-16,-1,17,-2,1,
  -9,-26,-9,-10,-2,-4,3,-3, -14,2,-11,-2,-5,2,14,5, -35,-8,11,2,8,15,-3,1, -1,-18,-9,10,-15,-25,-31,-50],
 [-65,23,16,-15,-56,-34,2,13, 29,-1,-20,-7,-8,-4,-38,-29, -9,24,2,-16,-20,6,22,-22, -17,-20,-12,-27,-30,-25,-14,-36,
  -49,-1,-27,-39,-46,-44,-33,-51, -14,-14,-22,-46,-44,-30,-15,-27, 1,7,-8,-64,-43,-16,9,8, -15,36,12,-54,8,-28,24,14]]
_EGP = [
 [0,0,0,0,0,0,0,0, 178,173,158,134,147,132,165,187, 94,100,85,67,56,53,82,84, 32,24,13,5,-2,4,17,17,
  13,9,-3,-7,-7,-8,3,-1, 4,7,-6,1,0,-5,-1,-8, 13,8,8,10,13,0,2,-7, 0,0,0,0,0,0,0,0],
 [-58,-38,-13,-28,-31,-27,-63,-99, -25,-8,-25,-2,-9,-25,-24,-52, -24,-20,10,9,-1,-9,-19,-41, -17,3,22,22,22,11,8,-18,
  -18,-6,16,25,16,17,4,-18, -23,-3,-1,15,10,-3,-20,-22, -42,-20,-10,-5,-2,-20,-23,-44, -29,-51,-23,-15,-22,-18,-50,-64],
 [-14,-21,-11,-8,-7,-9,-17,-24, -8,-4,7,-12,-3,-13,-4,-14, 2,-8,0,-1,-2,6,0,4, -3,9,12,9,14,10,3,2,
  -6,3,13,19,7,10,-3,-9, -12,-3,8,10,13,3,-7,-15, -14,-18,-7,-1,4,-9,-15,-27, -23,-9,-23,-5,-9,-16,-5,-17],
 [13,10,18,15,12,12,8,5, 11,13,13,11,-3,3,8,3, 7,7,7,5,4,-3,-5,-3, 4,3,13,1,2,1,-1,2,
  3,5,8,4,-5,-6,-8,-11, -4,0,-5,-1,-7,-12,-8,-16, -6,-6,0,2,-9,-9,-11,-3, -9,2,3,-1,-5,-13,4,-20],
 [-9,22,22,27,27,19,10,20, -17,20,32,41,58,25,30,0, -20,6,9,49,47,35,19,9, 3,22,24,45,57,40,57,36,
  -18,28,19,47,31,34,39,23, -16,-27,15,6,9,17,10,5, -22,-23,-30,-16,-16,-23,-36,-32, -33,-28,-22,-43,-5,-32,-20,-41],
 [-74,-35,-18,-18,-11,15,4,-17, -12,17,14,17,17,38,23,11, 10,17,23,15,20,45,44,13, -8,22,24,27,26,33,26,3,
  -18,-4,21,24,27,23,9,-11, -19,-3,11,21,23,16,7,-9, -27,-11,4,13,14,4,-5,-17, -53,-34,-21,-11,-28,-14,-24,-43]]

MGT = np.zeros((16, 128), np.int64)
EGT = np.zeros((16, 128), np.int64)
FEAT = np.zeros((2, 16, 128), np.int64)     # entrada de la red según perspectiva, pieza y casilla
for _t in range(6):
    for _s in range(64):
        _q = (_s >> 3) * 16 + (_s & 7)
        MGT[_t + 1, _q] = _MGV[_t] + _MGP[_t][_s ^ 56]
        EGT[_t + 1, _q] = _EGV[_t] + _EGP[_t][_s ^ 56]
        MGT[_t + 9, _q] = -_MGV[_t] - _MGP[_t][_s]
        EGT[_t + 9, _q] = -_EGV[_t] - _EGP[_t][_s]
        for _c in range(2):
            for _v in range(2):
                FEAT[_v, _t + 1 + 8 * _c, _q] = ((_c ^ _v) * 6 + _t) * 64 + (_s ^ (56 * _v))
PESO_FASE = np.array([0, 0, 1, 1, 2, 4, 0, 0, 0, 0, 1, 1, 2, 4, 0, 0], np.int64)
VALOR = np.array([0, 100, 320, 330, 500, 950, 20000, 0], np.int64)
_r = np.random.default_rng(2024)
ZOB = _r.integers(-2**62, 2**62, (16, 128), np.int64)
ZENR = _r.integers(-2**62, 2**62, 16, np.int64)
ZPASO = _r.integers(-2**62, 2**62, 129, np.int64)   # el último índice (-1) = sin captura al paso
ZPASO[128] = 0
ZTURNO = int(_r.integers(-2**62, 2**62))
CABALLO = np.array([33, 31, 18, 14, -33, -31, -18, -14], np.int64)
DIRS = np.array([16, -16, 1, -1, 17, 15, -17, -15], np.int64)   # 4 rectas y 4 diagonales
MASC = np.full(128, 15, np.int64)            # derechos de enroque que quedan al tocar una casilla
MASC[[0, 4, 7]] = [13, 12, 14]
MASC[[112, 116, 119]] = [7, 3, 11]
LMR = np.array([[0 if d < 1 or n < 1 else int(0.75 + np.log(d) * np.log(n) / 2.25)
                 for n in range(256)] for d in range(MAXPLY)], np.int64)


# ---------------------------------------------------------------- tablero
@njit(cache=True, inline="always")
def _trozo(F, i):
    """H neuronas seguidas; recorrer un trozo permite usar instrucciones vectoriales."""
    return F[i:i + H]


@njit(cache=True)
def _poner0(E, p, s):
    M = E.m
    c = p >> 3
    n = M[NUM + c]
    M[PL + 16 * c + n] = s
    M[PX + s] = n
    M[NUM + c] = n + 1
    M[BD + s] = p
    if p & 7 == 6:
        M[REY + c] = s


@njit(cache=True)
def _quitar0(E, s):
    M = E.m
    c = M[BD + s] >> 3
    n = M[NUM + c] - 1
    M[NUM + c] = n
    u = M[PL + 16 * c + n]
    i = M[PX + s]
    M[PL + 16 * c + i] = u
    M[PX + u] = i
    M[BD + s] = 0


@njit(cache=True, fastmath=True)
def _sumar(E, p, s, signo):
    M, F = E.m, E.f
    M[HASH] ^= ZOB[p, s]
    M[MG] += signo * MGT[p, s]
    M[EG] += signo * EGT[p, s]
    M[FASE] += signo * PESO_FASE[p]
    if M[USARED]:
        sp = M[SP]
        g = np.float32(signo)
        for v in range(2):
            w = _trozo(F, W1 + FEAT[v, p, s] * H)
            x = _trozo(F, ACC + (2 * sp + v) * H)
            for i in range(H):
                x[i] += g * w[i]


@njit(cache=True)
def _poner(E, p, s):
    _poner0(E, p, s)
    _sumar(E, p, s, 1)


@njit(cache=True)
def _quitar(E, s):
    M = E.m
    _sumar(E, M[BD + s], s, -1)
    _quitar0(E, s)


@njit(cache=True)
def _guardar(E, m, cap):
    """Apila el estado y prepara el siguiente nivel."""
    M, F = E.m, E.f
    sp = M[SP]
    M[UNDO + 10 * sp + 0] = m
    M[UNDO + 10 * sp + 1] = cap
    for i in range(1, 9):
        if i != SP:
            M[UNDO + 10 * sp + i + 1] = M[i]
    M[HK + sp] = M[HASH]
    M[SP] = sp + 1
    if M[USARED]:
        for v in range(2):
            x = _trozo(F, ACC + (2 * sp + v) * H)
            y = _trozo(F, ACC + (2 * sp + 2 + v) * H)
            for i in range(H):
                y[i] = x[i]


@njit(cache=True)
def _restaurar(E):
    M = E.m
    sp = M[SP] - 1
    for i in range(1, 9):
        if i != SP:
            M[i] = M[UNDO + 10 * sp + i + 1]
    M[SP] = sp
    M[TURNO] ^= 1


@njit(cache=True)
def mover(E, m):
    M = E.m
    a, b, pr, tipo = m & 127, (m >> 7) & 127, (m >> 14) & 7, m >> 17
    yo = M[TURNO]
    p = M[BD + a]
    cs = b if tipo != 1 else (b - 16 if yo == 0 else b + 16)
    cap = M[BD + cs] if tipo != 2 else 0
    _guardar(E, m, cap)
    M[HASH] ^= ZPASO[M[PASO]] ^ ZENR[M[ENROQUE]] ^ ZTURNO
    if cap:
        _quitar(E, cs)
    _quitar(E, a)
    _poner(E, (pr | (p & 8)) if pr else p, b)
    if tipo == 2:
        ta, tb = (b + 1, b - 1) if b > a else (b - 2, b + 1)
        t = M[BD + ta]
        _quitar(E, ta)
        _poner(E, t, tb)
    M[ENROQUE] &= MASC[a] & MASC[b]
    M[PASO] = -1
    if tipo == 3:       # solo se apunta si un peón rival puede capturar
        rival = 1 | ((yo ^ 1) << 3)
        for d in (-1, 1):
            if not ((b + d) & 0x88) and M[BD + b + d] == rival:
                M[PASO] = (a + b) >> 1
    M[RELOJ] = 0 if cap or p & 7 == 1 else M[RELOJ] + 1
    M[TURNO] = yo ^ 1
    M[HASH] ^= ZPASO[M[PASO]] ^ ZENR[M[ENROQUE]]


@njit(cache=True)
def deshacer(E):
    M = E.m
    _restaurar(E)
    sp, yo = M[SP], M[TURNO]
    m, cap = M[UNDO + 10 * sp + 0], M[UNDO + 10 * sp + 1]
    a, b, pr, tipo = m & 127, (m >> 7) & 127, (m >> 14) & 7, m >> 17
    p = M[BD + b]
    _quitar0(E, b)
    _poner0(E, (1 | (p & 8)) if pr else p, a)
    if cap:
        _poner0(E, cap, b if tipo != 1 else (b - 16 if yo == 0 else b + 16))
    if tipo == 2:
        ta, tb = (b + 1, b - 1) if b > a else (b - 2, b + 1)
        t = M[BD + tb]
        _quitar0(E, tb)
        _poner0(E, t, ta)


@njit(cache=True)
def pasar(E):
    M = E.m
    _guardar(E, 0, 0)
    M[HASH] ^= ZPASO[M[PASO]] ^ ZTURNO
    M[PASO] = -1
    M[RELOJ] += 1
    M[TURNO] ^= 1


@njit(cache=True)
def atacada(E, s, c):
    """¿Ataca el bando c la casilla s?"""
    M = E.m
    k = c << 3
    d = -16 if c == 0 else 16
    for x in (s + d - 1, s + d + 1):
        if not (x & 0x88) and M[BD + x] == 1 | k:
            return True
    for i in range(8):
        x = s + CABALLO[i]
        if not (x & 0x88) and M[BD + x] == 2 | k:
            return True
    for i in range(8):
        d = DIRS[i]
        x = s + d
        if not (x & 0x88) and M[BD + x] == 6 | k:
            return True
        while not (x & 0x88):
            p = M[BD + x]
            if p:
                if p == 5 | k or p == (4 if i < 4 else 3) | k:
                    return True
                break
            x += d
    return False


@njit(cache=True)
def en_jaque(E):
    M = E.m
    c = M[TURNO]
    return atacada(E, M[REY + c], c ^ 1)


@njit(cache=True)
def generar(E, fila, solo_capturas):
    """Jugadas pseudolegales en la fila dada; devuelve cuántas."""
    M = E.m
    n = 0
    yo = M[TURNO]
    for k in range(M[NUM + yo]):
        a = M[PL + 16 * yo + k]
        t = M[BD + a] & 7
        if t == 1:
            d = 16 if yo == 0 else -16
            ult = 7 if yo == 0 else 0
            for lado in (-1, 1):
                b = a + d + lado
                if b & 0x88:
                    continue
                x = M[BD + b]
                if x and x >> 3 != yo:
                    if b >> 4 == ult:
                        for pr in (5, 2, 4, 3):
                            M[MV + 256 * fila + n] = a | b << 7 | pr << 14
                            n += 1
                    else:
                        M[MV + 256 * fila + n] = a | b << 7
                        n += 1
                elif b == M[PASO]:
                    M[MV + 256 * fila + n] = a | b << 7 | 1 << 17
                    n += 1
            b = a + d
            if not M[BD + b]:
                if b >> 4 == ult:
                    for pr in (5, 2, 4, 3):
                        if pr == 5 or not solo_capturas:
                            M[MV + 256 * fila + n] = a | b << 7 | pr << 14
                            n += 1
                elif not solo_capturas:
                    M[MV + 256 * fila + n] = a | b << 7
                    n += 1
                    if a >> 4 == (1 if yo == 0 else 6) and not M[BD + b + d]:
                        M[MV + 256 * fila + n] = a | (b + d) << 7 | 3 << 17
                        n += 1
            continue
        salta = t == 2 or t == 6
        i0, i1 = (4, 8) if t == 3 else ((0, 4) if t == 4 else (0, 8))
        for i in range(i0, i1):
            d = CABALLO[i] if t == 2 else DIRS[i]
            b = a + d
            while not (b & 0x88):
                x = M[BD + b]
                if x:
                    if x >> 3 != yo:
                        M[MV + 256 * fila + n] = a | b << 7
                        n += 1
                    break
                if not solo_capturas:
                    M[MV + 256 * fila + n] = a | b << 7
                    n += 1
                if salta:
                    break
                b += d
        if t == 6 and not solo_capturas:
            der = M[ENROQUE] >> (2 * yo)
            if der & 3 and not atacada(E, a, yo ^ 1):
                if der & 1 and not M[BD + a + 1] and not M[BD + a + 2] and not atacada(E, a + 1, yo ^ 1):
                    M[MV + 256 * fila + n] = a | (a + 2) << 7 | 2 << 17
                    n += 1
                if der & 2 and not M[BD + a - 1] and not M[BD + a - 2] and not M[BD + a - 3] \
                        and not atacada(E, a - 1, yo ^ 1):
                    M[MV + 256 * fila + n] = a | (a - 2) << 7 | 2 << 17
                    n += 1
    return n


@njit(cache=True)
def generar_legales(E, fila):
    M = E.m
    n = generar(E, fila, False)
    yo = M[TURNO]
    k = 0
    for i in range(n):
        m = M[MV + 256 * fila + i]
        mover(E, m)
        if not atacada(E, M[REY + yo], yo ^ 1):
            M[MV + 256 * fila + k] = m
            k += 1
        deshacer(E)
    return k


@njit(_I(_M, _I), cache=True)
def perft(E, d):
    M = E.m
    n = generar_legales(E, d)
    if d == 1:
        return n
    t = 0
    for i in range(n):
        mover(E, M[MV + 256 * d + i])
        t += perft(E, d - 1)
        deshacer(E)
    return t


@njit(cache=True)
def repeticiones(E):
    M = E.m
    sp, h, n = M[SP], M[HASH], 0
    for i in range(sp - 4, max(-1, sp - M[RELOJ] - 1), -2):
        if M[HK + i] == h:
            n += 1
    return n


@njit(cache=True)
def sin_material(E):
    M = E.m
    if M[NUM] + M[NUM + 1] > 3:
        return False
    for c in range(2):
        for k in range(M[NUM + c]):
            if M[BD + M[PL + 16 * c + k]] & 7 in (1, 4, 5):
                return False
    return True


# ---------------------------------------------------------------- evaluación
@njit(cache=True)
def evaluar_tablas(E):
    M = E.m
    f = min(M[FASE], 24)
    s = (M[MG] * f + M[EG] * (24 - f)) // 24
    return (s if M[TURNO] == 0 else -s) + 10


@njit(cache=True, fastmath=True)
def evaluar(E):
    """Centipeones desde el punto de vista de quien mueve: tablas + corrección de la red."""
    M, F = E.m, E.f
    s = evaluar_tablas(E)
    if M[USARED]:
        yo, sp = M[TURNO], M[SP]
        o = F[B2]
        for v in range(2):
            a = _trozo(F, ACC + (2 * sp + (yo ^ v)) * H)
            w = _trozo(F, W2 + v * H)
            for i in range(H):
                x = min(max(a[i], np.float32(0)), np.float32(1))
                o += x * x * w[i]
        s += int(o * ESCALA)
    s = s * (200 - M[RELOJ]) // 200
    return max(-20000, min(20000, s))


@njit(cache=True, fastmath=True)
def refrescar(E):
    """Calcula desde cero la capa oculta de la posición actual."""
    M, F = E.m, E.f
    sp = M[SP]
    for v in range(2):
        for i in range(H):
            F[ACC + (2 * sp + v) * H + i] = F[B1 + i]
        for c in range(2):
            for k in range(M[NUM + c]):
                s = M[PL + 16 * c + k]
                f = FEAT[v, M[BD + s], s]
                for i in range(H):
                    F[ACC + (2 * sp + v) * H + i] += F[W1 + f * H + i]


# ---------------------------------------------------------------- búsqueda
@njit(cache=True)
def _puntuar(E, fila, n, tm, ply):
    M = E.m
    yo = M[TURNO]
    for i in range(n):
        m = M[MV + 256 * fila + i]
        b, pr = (m >> 7) & 127, (m >> 14) & 7
        x = M[BD + b] & 7
        if m == tm:
            s = 1 << 40
        elif x or pr == 5 or m >> 17 == 1:
            s = (1 << 30) + VALOR[max(x, 1)] * 64 + VALOR[pr] * 64 - VALOR[M[BD + (m & 127)] & 7] // 10
        elif m == M[KIL + 2 * ply + 0]:
            s = 1 << 29
        elif m == M[KIL + 2 * ply + 1]:
            s = 1 << 28
        else:
            s = M[HIS + (yo << 14) + ((m & 127) << 7) + b]
        M[SC + 256 * fila + i] = s


@njit(cache=True)
def _siguiente(E, fila, i, n):
    M = E.m
    a, z = MV + 256 * fila, SC + 256 * fila
    j = i
    for k in range(i + 1, n):
        if M[z + k] > M[z + j]:
            j = k
    M[a + i], M[a + j] = M[a + j], M[a + i]
    M[z + i], M[z + j] = M[z + j], M[z + i]
    return M[a + i]


@njit(cache=True)
def _parar(E):
    M = E.m
    M[NODOS] += 1
    if M[NODOS] >= M[LIMITE]:
        M[PARAR] = 1
    return M[PARAR]


@njit(_I(_M, _I, _I, _I), cache=True)
def quietud(E, alfa, beta, ply):
    """Sigue solo capturas (o todas las salidas de un jaque) hasta una posición tranquila."""
    M = E.m
    if _parar(E):
        return 0
    jaque = en_jaque(E)
    if ply >= MAXPLY - 2:
        return evaluar(E)
    mejor = -INF
    base = 0
    if not jaque:
        base = mejor = evaluar(E)
        if mejor >= beta:
            return mejor
        alfa = max(alfa, mejor)
    n = generar(E, ply, not jaque)
    _puntuar(E, ply, n, 0, ply)
    yo = M[TURNO]
    peon = 1 | ((yo ^ 1) << 3)
    d = 16 if yo == 0 else -16
    legales = 0
    for i in range(n):
        m = _siguiente(E, ply, i, n)
        if not jaque and not (m >> 14) & 7:
            b = (m >> 7) & 127
            vic = VALOR[max(M[BD + b] & 7, 1)]
            if base + vic + 200 <= alfa:
                continue
            if VALOR[M[BD + (m & 127)] & 7] > vic + 50:     # captura cara defendida por un peón
                malo = False
                for x in (b + d - 1, b + d + 1):
                    if not (x & 0x88) and M[BD + x] == peon:
                        malo = True
                if malo:
                    continue
        mover(E, m)
        if atacada(E, M[REY + yo], yo ^ 1):
            deshacer(E)
            continue
        legales += 1
        s = -quietud(E, -beta, -alfa, ply + 1)
        deshacer(E)
        if M[PARAR]:
            return 0
        if s > mejor:
            mejor = s
            if s > alfa:
                alfa = s
                if s >= beta:
                    break
    if jaque and legales == 0:
        return -MATE + ply
    return mejor


@njit(_I(_M, _I, _I, _I, _I), cache=True)
def buscar(E, prof, alfa, beta, ply):
    M = E.m
    jaque = en_jaque(E)
    if jaque:
        prof += 1
    if prof <= 0:
        return quietud(E, alfa, beta, ply)
    if _parar(E):
        return 0
    if ply:
        if repeticiones(E) or sin_material(E) or (M[RELOJ] >= 100 and not jaque):
            return 0
        if ply >= MAXPLY - 2:
            return evaluar(E)
        alfa, beta = max(alfa, -MATE + ply), min(beta, MATE - ply - 1)
        if alfa >= beta:
            return alfa
    pv = beta - alfa > 1
    h = M[HASH]
    idx = TTB + 2 * (h & M[TT])
    tm = 0
    if M[idx] == h:
        x = M[idx + 1]
        tm = x & 0xFFFFF
        s = ((x >> 20) & 0xFFFF) - 32768
        s = s - ply if s > MATE - 500 else (s + ply if s < -MATE + 500 else s)
        f = x >> 44
        if ply and not pv and (x >> 36) & 0xFF >= prof \
                and (f == 0 or (f == 1 and s >= beta) or (f == 2 and s <= alfa)):
            return s
    yo = M[TURNO]
    ev = 0 if jaque else evaluar(E)
    if not pv and not jaque and abs(beta) < MATE - 500:
        if prof <= 6 and ev - 80 * prof >= beta:
            return ev
        # Jugada nula: si aun pasando gano, no hace falta mirar más (salvo finales de peones)
        piezas = 0
        for k in range(M[NUM + yo]):
            piezas += 1 < M[BD + M[PL + 16 * yo + k]] & 7 < 6
        nulo = M[UNDO + 10 * (M[SP] - 1)] == 0      # nunca dos seguidas
        if not nulo and prof >= 3 and ev >= beta and piezas:
            pasar(E)
            s = -buscar(E, prof - 3 - prof // 4, -beta, -beta + 1, ply + 1)
            _restaurar(E)
            if M[PARAR]:
                return 0
            if s >= beta:
                return s if s < MATE - 500 else beta
    if tm == 0 and prof >= 5:
        prof -= 1
    n = generar(E, ply, False)
    _puntuar(E, ply, n, tm, ply)
    mejor, mm, a0, legales = -INF, 0, alfa, 0
    for i in range(n):
        m = _siguiente(E, ply, i, n)
        a, b = m & 127, (m >> 7) & 127
        tranquila = M[BD + b] == 0 and m >> 14 & 7 == 0 and m >> 17 != 1
        if tranquila and not pv and not jaque and mejor > -MATE + 500:
            if prof <= 4 and legales > 4 + 3 * prof * prof:
                continue
            if prof <= 5 and ev + 100 + 90 * prof <= alfa:
                continue
        mover(E, m)
        if atacada(E, M[REY + yo], yo ^ 1):
            deshacer(E)
            continue
        legales += 1
        if legales == 1:
            s = -buscar(E, prof - 1, -beta, -alfa, ply + 1)
        else:
            r = 0
            if prof >= 3 and legales > 3 and tranquila and not jaque:
                r = LMR[min(prof, MAXPLY - 1), legales]
                r -= pv + (M[HIS + (yo << 14) + (a << 7) + b] > 4000) + (m == M[KIL + 2 * ply + 0] or m == M[KIL + 2 * ply + 1])
                r += M[HIS + (yo << 14) + (a << 7) + b] < -4000
                r = max(0, min(r, prof - 2))
            s = -buscar(E, prof - 1 - r, -alfa - 1, -alfa, ply + 1)
            if s > alfa and r:
                s = -buscar(E, prof - 1, -alfa - 1, -alfa, ply + 1)
            if alfa < s < beta:
                s = -buscar(E, prof - 1, -beta, -alfa, ply + 1)
        deshacer(E)
        if M[PARAR]:
            return 0
        if s > mejor:
            mejor, mm = s, m
            if s > alfa:
                alfa = s
                if ply == 0:
                    M[KIL + 2 * (MAXPLY - 1) + 0] = m        # mejor jugada de la raíz
                if s >= beta:
                    if tranquila:
                        if M[KIL + 2 * ply + 0] != m:
                            M[KIL + 2 * ply + 1] = M[KIL + 2 * ply + 0]
                            M[KIL + 2 * ply + 0] = m
                        bono = min(prof * prof * 16, 1600)
                        for j in range(i + 1):
                            q = M[MV + 256 * ply + j]
                            if M[BD + ((q >> 7) & 127)] == 0:
                                x = M[HIS + (yo << 14) + ((q & 127) << 7) + ((q >> 7) & 127)]
                                g = bono if j == i else -bono
                                M[HIS + (yo << 14) + ((q & 127) << 7) + ((q >> 7) & 127)] = x + g - x * bono // 16384
                    break
    if legales == 0:
        return -MATE + ply if jaque else 0
    f = 1 if mejor >= beta else (0 if alfa > a0 else 2)
    if f == 2:
        mm = tm
    s = mejor + ply if mejor > MATE - 500 else (mejor - ply if mejor < -MATE + 500 else mejor)
    M[idx] = h
    M[idx + 1] = mm | (s + 32768) << 20 | min(prof, 255) << 36 | f << 44
    return mejor


@njit(cache=True, nogil=True)
def pensar(E, nodos, prof_max):
    """Profundización iterativa. Devuelve (jugada, puntuación, profundidad)."""
    M = E.m
    M[NODOS], M[LIMITE], M[PARAR] = 0, nodos, 0
    M[KIL:HIS] = 0
    for i in range(HIS, MV):
        M[i] //= 4
    n = generar_legales(E, 0)
    if n == 0:
        return 0, 0, 0
    jugada, punt, hecha = M[MV + 256 * 0 + 0], 0, 0
    for prof in range(1, min(prof_max, 64) + 1):
        v = 25 if prof >= 5 else 2 * INF
        while True:
            M[KIL + 2 * (MAXPLY - 1) + 0] = 0
            alfa, beta = max(punt - v, -INF), min(punt + v, INF)
            s = buscar(E, prof, alfa, beta, 0)
            m = M[KIL + 2 * (MAXPLY - 1) + 0]
            if m:
                jugada = m
            if M[PARAR]:
                return jugada, punt, hecha
            if alfa < s < beta:
                break
            v *= 4
        punt, hecha = s, prof
        if abs(s) > MATE - 500 and prof > 2 * (MATE - abs(s)):
            break
    return jugada, punt, hecha


# ---------------------------------------------------------------- capa de Python
def crear(red=None, bits_tt=20):
    """Crea un motor. red=None: solo tablas; si no, un dict/npz con w1, b1, w2, b2."""
    if red is not None and len(red["b1"]) != H:
        raise ValueError(f"La red es de {len(red['b1'])} neuronas y este proceso está preparado para {H}: "
                         "pon su ruta en la variable de entorno AJEDREZ_RED antes de arrancar")
    E = Motor(np.zeros(TTB + (2 << bits_tt), np.int64), np.zeros(ACC + 2 * H * MAXHIST, np.float32))
    E.m[TT] = (1 << bits_tt) - 1
    if red is not None:
        E.m[USARED] = 1
        E.f[:ACC - H + 1] = np.concatenate([np.ravel(red[k]) for k in ("w1", "b1", "w2", "b2")])
    poner_fen(E, INICIAL)
    return E


def cargar_red(ruta=RED):
    return dict(np.load(ruta)) if os.path.exists(ruta) else None


def poner_fen(E, fen):
    tab, turno, enr, paso, *resto = fen.split()
    M = E.m
    M[:USARED] = 0
    M[USARED + 1:TT] = 0
    M[BD:PL] = 0
    for r, fila in enumerate(tab.split("/")):
        c = 0
        for x in fila:
            if x.isdigit():
                c += int(x)
            else:
                _poner(E, " PNBRQK".index(x.upper()) + (8 if x.islower() else 0), (7 - r) * 16 + c)
                c += 1
    M[TURNO] = turno == "b"
    M[ENROQUE] = sum(1 << i for i, x in enumerate("KQkq") if x in enr)
    M[PASO] = -1 if paso == "-" else casilla(paso)
    M[RELOJ] = min(int(resto[0]), 99) if resto else 0
    M[HASH] ^= ZPASO[M[PASO]] ^ ZENR[M[ENROQUE]] ^ (ZTURNO if turno == "b" else 0)
    M[HK:KIL] = 0
    refrescar(E)


def casilla(t):
    return (int(t[1]) - 1) * 16 + ord(t[0]) - 97


def texto(m):
    n = lambda s: chr(97 + (s & 7)) + str((s >> 4) + 1)
    return n(m & 127) + n((m >> 7) & 127) + " nbrq"[max(0, ((m >> 14) & 7) - 1)].strip()


def legales(E):
    return [int(m) for m in E.m[MV:MV + generar_legales(E, 0)]]


def final(E):
    """None si la partida sigue; si no, (resultado de las blancas, motivo)."""
    M = E.m
    if not legales(E):
        if en_jaque(E):
            return (0.0 if M[TURNO] == 0 else 1.0), "jaque mate"
        return 0.5, "ahogado"
    if repeticiones(E) >= 2:
        return 0.5, "triple repetición"
    if M[RELOJ] >= 100:
        return 0.5, "regla de los 50 movimientos"
    if sin_material(E):
        return 0.5, "material insuficiente"
    return None


def pensar_facil(E, ruido=600):
    """Nivel fácil: solo mira la respuesta a cada jugada y falla al valorarlas (ruido, en centipeones)."""
    mejor = None
    for m in legales(E):
        mover(E, m)
        f = final(E)
        s = (MATE if f[1] == "jaque mate" else 0) if f else -pensar(E, 1 << 60, 1)[1]
        deshacer(E)
        nota = s if s == MATE else random.gauss(s, ruido)
        if mejor is None or nota > mejor[0]:
            mejor = nota, m, s
    return mejor[1], mejor[2], 2


def pensar_tiempo(E, segundos, prof_max=64):
    """Como pensar(), pero limitado por reloj."""
    pensar(E, 1, 1)     # si faltaba compilar, que no cuente en el reloj
    reloj = threading.Timer(segundos, lambda: E.m.__setitem__(LIMITE, 0))
    reloj.start()
    try:
        return pensar(E, 1 << 60, prof_max)
    finally:
        reloj.cancel()
