"""Aprende jugando contra sí mismo.

  python entrenar.py jugar 10          genera partidas durante 10 minutos (en datos/)
  python entrenar.py red nueva.npz     entrena una red con todas las partidas de datos/
  python entrenar.py duelo nueva.npz   enfrenta esa red al motor sin red (o a otra: duelo a.npz b.npz)
  python entrenar.py duelo nueva.npz - 1000    lo mismo con 1000 partidas
  python entrenar.py reloj nueva.npz red.npz 1000   duelo con el mismo tiempo real por jugada
"""
import glob
import os
import sys
import threading
import time

import numpy as np
from numba import njit

import ajedrez as A

DATOS = os.path.join(A.AQUI, "datos")
HILOS = max(1, (os.cpu_count() or 2) - 1)
VACIO = 768      # relleno para posiciones con menos de 32 piezas


# ---------------------------------------------------------------- partidas
@njit(cache=True, nogil=True)
def apertura(E, semilla, jugadas):
    """Unas jugadas al azar para que cada partida sea distinta. Falso si la partida se acaba."""
    np.random.seed(semilla)
    M = E.m
    for _ in range(jugadas):
        n = A.generar_legales(E, 0)
        if n == 0:
            return False
        A.mover(E, M[A.MV + np.random.randint(n)])
    return A.generar_legales(E, 0) > 0


@njit(cache=True, nogil=True)
def partida(E, G, nodos_e, nodos_g, piezas, info):
    """E juega con blancas y G con negras (pueden ser el mismo motor).

    Guarda las posiciones tranquilas en piezas/info y devuelve (cuántas, resultado de las blancas).
    info: turno, puntuación de la búsqueda.
    """
    n = racha = 0
    dos = nodos_g > 0
    while True:
        blancas = E.m[A.TURNO] == 0
        X = E if blancas or not dos else G
        M = X.m
        m, s, _ = A.pensar(X, nodos_e if blancas or not dos else nodos_g, 40)
        jaque = A.en_jaque(X)
        if m == 0:
            return n, (0.5 if not jaque else (0.0 if blancas else 1.0))
        if M[A.RELOJ] >= 100 or A.repeticiones(X) >= 2 or A.sin_material(X) or M[A.SP] > 400:
            return n, 0.5
        racha = racha + 1 if abs(s) > 1500 else 0
        if racha >= 4 or abs(s) > A.MATE - 500:
            return n, (1.0 if (s > 0) == blancas else 0.0)
        # Las posiciones con jaque o captura pendiente confunden a una evaluación estática
        if not jaque and M[A.BD + ((m >> 7) & 127)] == 0 and m >> 14 == 0 and n < len(info) and abs(s) < 1500:
            k = 0
            for c in range(2):
                for i in range(M[A.NUM + c]):
                    q = M[A.PL + 16 * c + i]
                    piezas[n, k] = A.FEAT[0, M[A.BD + q], q]
                    k += 1
            piezas[n, k:] = VACIO
            info[n, 0] = M[A.TURNO]
            info[n, 1] = s
            n += 1
        A.mover(E, m)
        if dos:
            A.mover(G, m)


def en_hilos(f):
    """Ejecuta f(i) en varios hilos; numba suelta el GIL, así que van de verdad en paralelo."""
    hs = [threading.Thread(target=f, args=(i,)) for i in range(HILOS)]
    [h.start() for h in hs]
    [h.join() for h in hs]


def jugar(minutos, nodos=1200, red=None):
    os.makedirs(DATOS, exist_ok=True)
    red = A.cargar_red(red or A.RED)
    fin = time.time() + minutos * 60
    todo = []

    def hilo(i):
        E = A.crear(red, 15)
        rng = np.random.default_rng()
        P, I = np.empty((400, 32), np.int16), np.empty((400, 2), np.int16)
        while time.time() < fin:
            A.poner_fen(E, A.INICIAL)
            if not apertura(E, int(rng.integers(2**31)), int(rng.integers(7, 11))):
                continue
            if abs(A.pensar(E, nodos, 40)[1]) > 300:    # apertura ya decidida: no enseña nada
                continue
            n, r = partida(E, E, nodos, 0, P, I)
            todo.append((P[:n].copy(), I[:n].copy(), np.full(n, r, np.float32)))

    en_hilos(hilo)
    P, I, R = (np.concatenate(x) for x in zip(*todo))
    ruta = os.path.join(DATOS, f"partidas-{int(time.time())}.npz")
    np.savez_compressed(ruta, piezas=P, info=I, resultado=R, partidas=len(todo))
    print(f"{len(todo)} partidas, {len(P)} posiciones; blancas {R.mean():.2f} -> {ruta}")


# ---------------------------------------------------------------- red neuronal
@njit(cache=True, nogil=True, fastmath=True)
def _lote(w1, b1, w2, b2, X, base, meta, g1, gb1, g2, gb2):
    """Error de un lote y gradientes. Capa oculta: recorte a [0,1] y cuadrado."""
    H = A.H
    h = np.empty((2, H), np.float32)
    perdida = 0.0
    for j in range(len(X)):
        o = b2[0]
        for v in range(2):
            a = h[v]
            a[:] = b1
            for k in range(32):
                f = X[j, v, k]
                if f == VACIO:
                    break
                w = w1[f]
                for i in range(H):
                    a[i] += w[i]
            w = w2[v]
            for i in range(H):
                a[i] = min(max(a[i], np.float32(0)), np.float32(1))
                o += a[i] * a[i] * w[i]
        p = 1 / (1 + np.exp(-(base[j] + o)))
        t = meta[j]
        perdida += (p - t) ** 2
        e = np.float32((p - t) / len(X))
        gb2[0] += e
        for v in range(2):
            a, w, g = h[v], w2[v], g2[v]
            for i in range(H):
                x = a[i]
                g[i] += e * x * x
                a[i] = 2 * e * w[i] * x if x < 1 else np.float32(0)
            for i in range(H):
                gb1[i] += a[i]
            for k in range(32):
                f = X[j, v, k]
                if f == VACIO:
                    break
                g = g1[f]
                for i in range(H):
                    g[i] += a[i]
    return perdida / len(X)


_c, _t, _s = np.unravel_index(np.arange(768), (2, 6, 64))
_i = (_t + 1 + 8 * _c, (_s >> 3) * 16 + (_s & 7))
TABLAS = [np.append(x, 0) for x in (A.MGT[_i], A.EGT[_i], A.PESO_FASE[_i[0]])]


def entradas(P, turno, espejo):
    """Entradas de la red (quien mueve, rival) y evaluación por tablas; espejo cambia a<->h."""
    lleno = P < VACIO
    P = np.where(espejo[:, None] & lleno, P ^ 7, P).astype(np.int64)
    mg, eg, f = (x[P].sum(1) for x in TABLAS)
    f = np.minimum(f, 24)
    base = ((mg * f + eg * (24 - f)) / 24 * np.where(turno == 0, 1, -1) + 10) / A.ESCALA
    negras = np.where(lleno, ((P // 64 + 6) % 12) * 64 + (P % 64 ^ 56), VACIO)
    t = turno[:, None] == 0
    return np.stack([np.where(t, P, negras), np.where(t, negras, P)], 1), base.astype(np.float32)


def entrenar(salida, epocas=8, lote=4096, peso_busqueda=0.9, ritmo=0.001, espejo=0.5):
    ds = [np.load(f) for f in sorted(glob.glob(os.path.join(DATOS, "*.npz")))]
    P, I, R = (np.concatenate([d[k] for d in ds]) for k in ("piezas", "info", "resultado"))
    turno = I[:, 0]
    # Objetivo: mezcla de lo que vio la búsqueda y de cómo acabó la partida
    sig = lambda x: 1 / (1 + np.exp(-x))
    meta = (peso_busqueda * sig(I[:, 1] / A.ESCALA)
            + (1 - peso_busqueda) * np.where(turno == 0, R, 1 - R)).astype(np.float32)
    # Partidas enteras apartadas: 5% para elegir la mejor época y 5% para el examen final.
    # Si aumenta el número de piezas, ahí empieza otra partida.
    cuantas = (P < VACIO).sum(1)
    inicio = np.flatnonzero(np.diff(cuantas) > 0) + 1
    n, fin_val = (int(inicio[np.searchsorted(inicio, len(P) * x)]) for x in (0.90, 0.95))
    azar = np.random.default_rng(7).integers(-2**62, 2**62, VACIO + 1)
    clave = turno * azar[0] * 3         # una huella de 64 bits por posición: ocupa poca memoria
    for k in range(32):
        clave = clave + azar[P[:, k]]
    nuevas = ~np.isin(clave, clave[:n])         # sin posiciones repetidas del entrenamiento
    val = np.flatnonzero(nuevas[n:fin_val]) + n
    exa = np.flatnonzero(nuevas[fin_val:] & ~np.isin(clave[fin_val:], clave[n:fin_val])) + fin_val
    rng = np.random.default_rng(0)
    W = [rng.normal(0, 0.05, (768, A.H)), np.full(A.H, 0.2), rng.normal(0, 0.05, (2, A.H)), np.zeros(1)]
    W = [w.astype(np.float32) for w in W]
    m1, m2 = [np.zeros_like(w) for w in W], [np.zeros_like(w) for w in W]
    Xv, bv = entradas(P[val], turno[val], np.zeros(len(val), bool))
    nada = lambda: [np.zeros_like(w) for w in W]
    print(f"{n} posiciones para entrenar, {len(val)} para validar, {len(exa)} para el examen")
    print(f"validación solo con tablas: {np.mean((sig(bv) - meta[val]) ** 2):.5f}", flush=True)
    trozos, paso, total = 2, 0, epocas * (n // lote)
    mejor = 9.0
    for ep in range(epocas):
        orden = rng.permutation(n)
        suma = 0.0
        for k in range(n // lote):
            q = orden[k * lote:(k + 1) * lote]
            X, base = entradas(P[q], turno[q], rng.random(lote) < espejo)
            g = [nada() for _ in range(trozos)]
            res = [0.0] * trozos

            def f(i):
                c = slice(i, None, trozos)
                res[i] = _lote(*W, X[c], base[c], meta[q][c], *g[i])

            hs = [threading.Thread(target=f, args=(i,)) for i in range(trozos)]
            [h.start() for h in hs]
            [h.join() for h in hs]
            suma += sum(res) / trozos
            paso += 1
            lr = ritmo * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * paso / total)))
            for j, w in enumerate(W):       # Adam con un poco de decaimiento
                d = sum(x[j] for x in g) / trozos
                m1[j] += 0.1 * (d - m1[j])
                m2[j] += 0.001 * (d * d - m2[j])
                w -= lr * (m1[j] / (1 - 0.9 ** paso) / (np.sqrt(m2[j] / (1 - 0.999 ** paso)) + 1e-8) + 0.01 * w)
        ev = _lote(*W, Xv, bv, meta[val], *nada())
        print(f"época {ep + 1:2d}  entrenamiento {suma / (n // lote):.5f}  validación {ev:.5f}", flush=True)
        if ev < mejor:
            mejor = ev
            np.savez(salida, w1=W[0], b1=W[1], w2=W[2], b2=W[3])
    W = [np.load(salida)[k] for k in ("w1", "b1", "w2", "b2")]
    X, base = entradas(P[exa], turno[exa], np.zeros(len(exa), bool))
    print(f"guardada {salida}. Examen con partidas no vistas: tablas {np.mean((sig(base) - meta[exa]) ** 2):.5f}, "
          f"red {_lote(*W, X, base, meta[exa], *nada()):.5f}")


# ---------------------------------------------------------------- duelo
def velocidad(red):
    """Nodos por segundo, para dar a cada motor el mismo tiempo y no los mismos nodos."""
    E = A.crear(red, 16)
    A.pensar(E, 2000, 40)
    n, t = 0, time.perf_counter()
    for fen in ("r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 1",
                "8/2p2pk1/3p2p1/1p1P3p/1P2P2P/3R1KP1/2r5/8 w - - 0 1",
                "r2q1rk1/1b2bppp/p2ppn2/1p4P1/3BP3/2N2P2/PPPQ3P/2KR1B1R b - - 0 1"):
        A.poner_fen(E, fen)
        A.pensar(E, 250000, 60)
        n += E.m[A.NODOS]
    return n / (time.perf_counter() - t)


def duelo(a, b=None, partidas=150, nodos=5000):
    ra, rb = np.load(a), np.load(b) if b else None
    # Mediana de varias medidas alternadas: una sola sale mal si otro programa usa la CPU
    va, vb = np.median([(velocidad(ra), velocidad(rb)) for _ in range(9)], axis=0)
    na = int(nodos * va / max(va, vb))
    nb = int(nodos * vb / max(va, vb))
    print(f"{a}: {va / 1e3:.0f} mil nodos/s; {b or 'sin red'}: {vb / 1e3:.0f} mil nodos/s", flush=True)
    pares = []

    def hilo(i):
        Ea, Eb = A.crear(ra, 16), A.crear(rb, 16)
        rng = np.random.default_rng()
        P, I = np.empty((0, 32), np.int16), np.empty((0, 2), np.int16)
        while 2 * len(pares) < partidas:
            sem, largo, r = int(rng.integers(2**31)), int(rng.integers(6, 9)), []
            for (E, ne), (G, ng) in (((Ea, na), (Eb, nb)), ((Eb, nb), (Ea, na))):   # misma apertura, dos colores
                ok = True
                for X in (E, G):
                    A.poner_fen(X, A.INICIAL)
                    X.m[A.TTB:] = 0
                    ok = apertura(X, sem, largo) and ok
                if ok:
                    w = partida(E, G, ne, ng, P, I)[1]
                    r.append(w if E is Ea else 1 - w)
            if len(r) == 2:
                pares.append(r)

    en_hilos(hilo)
    return resumen(pares)


def resumen(pares):
    """Imprime el marcador y devuelve la puntuación y el margen más ancho de los dos."""
    x = np.array(pares)
    p = x.mean()
    # Las dos partidas de una pareja comparten apertura, así que lo independiente es la pareja.
    # También se da el margen contando cada partida suelta, que no depende de ese emparejamiento.
    por_pareja = 1.96 * x.mean(1).std(ddof=1) / np.sqrt(len(x))
    sueltas = 1.96 * x.std(ddof=1) / np.sqrt(x.size)
    elo = lambda p: -400 * np.log10(1 / min(max(p, 0.001), 0.999) - 1)
    rango = lambda e: f"{elo(p - e):+.0f} a {elo(p + e):+.0f}"
    print(f"{x.size} partidas: +{(x == 1).sum()} ={(x == .5).sum()} -{(x == 0).sum()}  {p:.1%}  Elo {elo(p):+.0f} "
          f"(95% por parejas: {rango(por_pareja)}; por partidas sueltas: {rango(sueltas)})", flush=True)
    return p, max(sueltas, por_pareja)


def duelo_reloj(a, b=None, partidas=1000, segundos=0.03):
    """Como duelo(), pero con el mismo tiempo real por jugada para los dos."""
    ra, rb = np.load(a), np.load(b) if b else None
    pares, prof = [], ([], [])

    def hilo(i):
        motores = A.crear(ra, 16), A.crear(rb, 16)
        rng = np.random.default_rng()
        turno = [0]

        def piensa(E):
            turno[0] += 1
            n = turno[0]

            def parar():
                time.sleep(segundos)        # en Windows, Python 3.11+ duerme con precisión de menos de 1 ms
                while turno[0] == n:        # insiste: el primer aviso se pierde si aún no había empezado
                    E.m[A.LIMITE] = 0
                    time.sleep(0.002)
            threading.Thread(target=parar, daemon=True).start()
            r = A.pensar(E, 1 << 60, 60)
            turno[0] += 1
            return r

        for E in motores:
            A.pensar(E, 2000, 5)            # que cargar el código no cuente en el reloj

        def una(sem, largo, a_blancas):
            for E in motores:
                A.poner_fen(E, A.INICIAL)
                E.m[A.TTB:] = 0
                if not apertura(E, sem, largo):
                    return None
            racha = 0
            while True:
                blancas = motores[0].m[A.TURNO] == 0
                f = A.final(motores[0])
                if f or motores[0].m[A.SP] > 400:
                    w = f[0] if f else 0.5
                    break
                k = 0 if blancas == a_blancas else 1
                m, s, d = piensa(motores[k])
                prof[k].append(d)
                racha = racha + 1 if abs(s) > 1500 else 0
                if racha >= 4 or abs(s) > A.MATE - 500:
                    w = 1.0 if (s > 0) == blancas else 0.0
                    break
                for E in motores:
                    A.mover(E, m)
            return w if a_blancas else 1 - w

        while 2 * len(pares) < partidas:
            sem, largo = int(rng.integers(2**31)), int(rng.integers(6, 9))
            r = [una(sem, largo, c) for c in (True, False)]     # misma apertura, dos colores
            if None not in r:
                pares.append(r)

    en_hilos(hilo)
    print(f"{segundos} s por jugada; profundidad media {np.mean(prof[0]):.1f} y {np.mean(prof[1]):.1f}")
    return resumen(pares)


if __name__ == "__main__":
    orden, *resto = sys.argv[1:] or [""]
    if orden == "jugar":
        jugar(float(resto[0]) if resto else 10)
    elif orden == "red":
        entrenar(resto[0] if resto else "nueva.npz")
    elif orden == "reloj":
        duelo_reloj(resto[0], None if resto[1:2] in ([], ["-"]) else resto[1], *map(int, resto[2:3]))
    elif orden == "duelo":
        duelo(resto[0], None if resto[1:2] in ([], ["-"]) else resto[1], *map(int, resto[2:3]))
    else:
        print(__doc__)
