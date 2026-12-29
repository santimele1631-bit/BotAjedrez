"""Aprende jugando contra sí mismo.

  python entrenar.py jugar 10          genera partidas durante 10 minutos (en datos/)
  python entrenar.py red nueva.npz     entrena una red de 64 neuronas con todas las partidas de datos/
  python entrenar.py red nueva.npz 32  lo mismo con 32 neuronas
  python entrenar.py examen a.npz b.npz    error de cada red en las partidas apartadas para el examen
  python entrenar.py duelo nueva.npz   enfrenta esa red al motor sin red (o a otra: duelo a.npz b.npz)
  python entrenar.py duelo nueva.npz - 1000    lo mismo con 1000 partidas
  python entrenar.py reloj nueva.npz red.npz 1000   duelo con el mismo tiempo real por jugada
                                       (el único que admite redes de distinto tamaño)
  python entrenar.py libro red.npz 1000     la misma red con libro de aperturas y sin él (pip install chess)
"""
import glob
import multiprocessing
import os
import sys
import threading
import time

import numpy as np
from numba import njit

if __name__ == "__main__" and sys.argv[1:2] == ["duelo"] and sys.argv[2:]:
    os.environ["AJEDREZ_RED"] = sys.argv[2]     # ajedrez.py toma el tamaño de esta red al importarse
import ajedrez as A
import libro as L

DATOS = os.path.join(A.AQUI, "datos")
ATAQUES = os.path.join(A.AQUI, "datos_ataque")
PARAR = os.path.join(A.AQUI, "PARAR")       # si aparece este archivo, todo guarda lo que lleva y se detiene
HILOS = max(1, (os.cpu_count() or 2) - 1)
VACIO = 768      # relleno para posiciones con menos de 32 piezas
CAPAS = "w1", "b1", "w2", "b2"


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


def parar():
    return os.path.exists(PARAR)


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
        while time.time() < fin and not parar():
            A.poner_fen(E, A.INICIAL)
            if not apertura(E, int(rng.integers(2**31)), int(rng.integers(7, 11))):
                continue
            if abs(A.pensar(E, nodos, 40)[1]) > 300:    # apertura ya decidida: no enseña nada
                continue
            n, r = partida(E, E, nodos, 0, P, I)
            todo.append((P[:n].copy(), I[:n].copy(), np.full(n, r, np.float32)))

    en_hilos(hilo)
    if not todo:
        return
    P, I, R = (np.concatenate(x) for x in zip(*todo))
    ruta = os.path.join(DATOS, f"partidas-{int(time.time())}.npz")
    np.savez_compressed(ruta, piezas=P, info=I, resultado=R, partidas=len(todo))
    print(f"{len(todo)} partidas, {len(P)} posiciones; blancas {R.mean():.2f} -> {ruta}")


# ---------------------------------------------------------------- red neuronal
@njit(cache=True, nogil=True, fastmath=True)
def _lote(w1, b1, w2, b2, X, base, meta, g1, gb1, g2, gb2):
    """Error de un lote y gradientes. Capa oculta: recorte a [0,1] y cuadrado."""
    H = len(b1)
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


def sig(x):
    return 1 / (1 + np.exp(-x))


def cargar_datos(peso_busqueda=0.9, parte_ataque=0.2):
    """Posiciones, turno, objetivo y reparto: cuáles para entrenar, para validar, para el examen y para el de ataques.

    Las de datos_ataque/ llevan la nota de Stockfish, que sustituye a la nuestra si la posición sale también en las partidas.
    """
    ds = [np.load(f) for f in sorted(glob.glob(os.path.join(DATOS, "*.npz")))]
    P, I, R = (np.concatenate([d[k] for d in ds]) for k in ("piezas", "info", "resultado"))
    turno = I[:, 0]
    # Objetivo: mezcla de lo que vio la búsqueda y de cómo acabó la partida
    meta = (peso_busqueda * sig(I[:, 1] / A.ESCALA)
            + (1 - peso_busqueda) * np.where(turno == 0, R, 1 - R)).astype(np.float32)
    # Partidas enteras apartadas: 5% para elegir la mejor época y 5% para el examen final.
    # Si aumenta el número de piezas, ahí empieza otra partida.
    cuantas = (P < VACIO).sum(1)
    inicio = np.flatnonzero(np.diff(cuantas) > 0) + 1
    n, fin_val = (int(inicio[np.searchsorted(inicio, len(P) * x)]) for x in (0.90, 0.95))
    azar = np.random.default_rng(7).integers(-2**62, 2**62, VACIO + 1)

    def huella(P, turno):               # 64 bits por posición: ocupa poca memoria
        clave = turno * azar[0] * 3
        for k in range(32):
            clave = clave + azar[P[:, k]]
        return clave

    clave = huella(P, turno)
    tren, exa_at = np.arange(n), np.zeros(0, np.int64)
    ds = [np.load(f) for f in sorted(glob.glob(os.path.join(ATAQUES, "ataques-*.npz")))]
    if ds:
        Pa, Ia, orig = (np.concatenate([d[k] for d in ds]) for k in ("piezas", "info", "origen"))
        orig = orig.astype(np.int64)
        ca = huella(Pa, Ia[:, 0])
        _, unica = np.unique(ca, return_index=True)
        Pa, Ia, orig, ca = (x[unica] for x in (Pa, Ia, orig, ca))
    nuevas = ~np.isin(clave, clave[:n])         # sin posiciones repetidas del entrenamiento
    val = np.flatnonzero(nuevas[n:fin_val]) + n
    exa = np.flatnonzero(nuevas[fin_val:] & ~np.isin(clave[fin_val:], clave[n:fin_val])) + fin_val
    if ds:
        con_nota = np.isin(clave, ca)
        tren, val, exa = (x[~con_nota[x]] for x in (tren, val, exa))
        # Reparto por tramos de partidas seguidas, no por posiciones sueltas; las derrotas, siempre a entrenar
        tramo = np.where(orig < 0, 2, (orig // 500 * 2654435761 % 2**32) % 20)
        i = np.arange(len(orig)) + len(P)
        t = i[tramo > 1]
        veces = int(np.clip(round(parte_ataque / (1 - parte_ataque) * len(tren) / len(t)), 1, 4))
        tren, val, exa_at = np.concatenate([tren, np.tile(t, veces)]), np.concatenate([val, i[tramo == 0]]), i[tramo == 1]
        print(f"{len(t)} ataques con nota de Stockfish para entrenar (cada uno {veces} veces por época)")
        P, turno = np.concatenate([P, Pa]), np.concatenate([turno, Ia[:, 0]])
        meta = np.concatenate([meta, sig(Ia[:, 1] / A.ESCALA).astype(np.float32)])
    return P, turno, meta, tren, val, exa, exa_at


def error(W, X, base, meta):
    return _lote(*W, X, base, meta, *[np.zeros_like(w) for w in W])


def examen(*redes):
    P, turno, meta, _, _, *examenes = cargar_datos()
    for nombre, exa in zip(("partidas", "ataques con nota de Stockfish"), examenes):
        if not len(exa):
            continue
        X, base = entradas(P[exa], turno[exa], np.zeros(len(exa), bool))
        print(f"examen de {nombre}, {len(exa)} posiciones no vistas: tablas {np.mean((sig(base) - meta[exa]) ** 2):.5f}")
        for r in redes:
            with np.load(r) as d:
                print(f"  {r} ({len(d['b1'])} neuronas): {error([d[k] for k in CAPAS], X, base, meta[exa]):.5f}", flush=True)


def entrenar(salida, neuronas=64, epocas=20, lote=4096, ritmo=0.003, espejo=0.5, decae=0.1):
    P, turno, meta, tren, val, exa, _ = cargar_datos()
    n = len(tren)
    rng = np.random.default_rng(0)
    W = [rng.normal(0, 0.05, (768, neuronas)), np.full(neuronas, 0.2), rng.normal(0, 0.05, (2, neuronas)), np.zeros(1)]
    W = [w.astype(np.float32) for w in W]
    m1, m2 = [np.zeros_like(w) for w in W], [np.zeros_like(w) for w in W]
    Xv, bv = entradas(P[val], turno[val], np.zeros(len(val), bool))
    nada = lambda: [np.zeros_like(w) for w in W]
    print(f"{n} posiciones para entrenar, {len(val)} para validar, {len(exa)} para el examen")
    print(f"validación solo con tablas: {np.mean((sig(bv) - meta[val]) ** 2):.5f}", flush=True)
    trozos, paso, total = 2, 0, epocas * (n // lote)
    mejor = 9.0
    for ep in range(epocas):
        orden = tren[rng.permutation(n)]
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
                w -= lr * (m1[j] / (1 - 0.9 ** paso) / (np.sqrt(m2[j] / (1 - 0.999 ** paso)) + 1e-8) + decae * w)
        ev = error(W, Xv, bv, meta[val])
        print(f"época {ep + 1:2d}  entrenamiento {suma / (n // lote):.5f}  validación {ev:.5f}", flush=True)
        if ev < mejor:
            mejor = ev
            np.savez(salida, **dict(zip(CAPAS, W)))
        if parar():
            break
    print(f"guardada {salida} (validación {mejor:.5f}); su nota final: python entrenar.py examen {salida}")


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
        while 2 * len(pares) < partidas and not parar():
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


def _motor(ruta, tubos, segundos):
    """Proceso de un solo motor. Por cada tubo (una partida) recibe jugadas, las hace y contesta con la suya."""
    red = dict(np.load(ruta)) if ruta else None

    def atender(tubo):
        E = A.crear(red, 16)
        turno = [0]
        A.pensar(E, 2000, 5)            # que cargar el código no cuente en el reloj
        tubo.send("listo")
        while True:
            for m in tubo.recv():
                if m is None:           # partida nueva
                    A.poner_fen(E, A.INICIAL)
                    E.m[A.TTB:] = 0
                else:
                    A.mover(E, m)
            turno[0] += 1

            def parar(n):       # n va como argumento: así un aviso viejo no corta la jugada siguiente
                time.sleep(segundos)        # en Windows, Python 3.11+ duerme con precisión de menos de 1 ms
                while turno[0] == n:        # insiste: el primer aviso se pierde si aún no había empezado
                    E.m[A.LIMITE] = 0
                    time.sleep(0.002)
            t = time.perf_counter()
            threading.Thread(target=parar, args=(turno[0],), daemon=True).start()
            r = A.pensar(E, 1 << 60, 60)
            t = time.perf_counter() - t
            turno[0] += 1
            tubo.send((*r, t))

    hs = [threading.Thread(target=atender, args=(t,), daemon=True) for t in tubos]
    [h.start() for h in hs]
    [h.join() for h in hs]


def _arrancar(ruta, segundos):
    """Lanza el proceso de un motor, con el tamaño de su red, y devuelve sus tubos cuando está listo."""
    ctx = multiprocessing.get_context("spawn")      # como en Windows; así funciona igual en todas partes
    aqui, alli = zip(*(ctx.Pipe() for _ in range(HILOS)))
    antes = os.environ.get("AJEDREZ_RED")
    os.environ["AJEDREZ_RED"] = ruta or A.RED       # el proceso hijo la lee al importar ajedrez.py
    try:
        proceso = ctx.Process(target=_motor, args=(ruta, alli, segundos), daemon=True)
        proceso.start()
    finally:
        os.environ.pop("AJEDREZ_RED")
        if antes:
            os.environ["AJEDREZ_RED"] = antes
    [t.close() for t in alli]       # si el proceso muere, leer su tubo da error en vez de esperar siempre
    [t.recv() for t in aqui]
    return proceso, aqui


def duelo_reloj(a, b=None, partidas=1000, segundos=0.03, con_libro=False):
    """Como duelo(), pero con el mismo tiempo real por jugada y cada motor en su propio proceso.

    con_libro: a juega con el libro de aperturas y b sin él, tras 0 a 4 medias jugadas de aperturas.txt.
    """
    libro, salidas = (L.cargar(), L.salidas()) if con_libro else ({}, [])
    # Uno detrás de otro: si son del mismo tamaño, el segundo aprovecha lo que compiló el primero
    procesos, tubos = zip(*(_arrancar(r, segundos) for r in (a, b)))
    pares, prof, tiempo = [], ([], []), ([], [])

    def hilo(i):
        E = A.crear(None, 4)        # árbitro: lleva la partida y decide cuándo acaba
        M = E.m
        rng = np.random.default_rng()

        def una(sem, largo, a_blancas):
            A.poner_fen(E, A.INICIAL)
            if con_libro:
                r = np.random.default_rng(sem)
                for m in salidas[r.integers(len(salidas))][:r.integers(5)]:
                    A.mover(E, m)
            elif not apertura(E, sem, largo):
                return None
            hechas = [None] + [int(M[A.UNDO + 10 * k]) for k in range(M[A.SP])]
            faltan = [hechas, hechas[:]]        # lo que cada motor aún no sabe
            racha = 0
            while True:
                blancas = M[A.TURNO] == 0
                f = A.final(E)
                if f or M[A.SP] > 400:
                    w = f[0] if f else 0.5
                    break
                k = 0 if blancas == a_blancas else 1
                m, s = L.consultar(libro, E) if k == 0 else None, 0
                if m is None:
                    tubos[k][i].send(faltan[k])
                    faltan[k] = []
                    m, s, d, t = tubos[k][i].recv()
                    prof[k].append(d)
                    tiempo[k].append(t)
                racha = racha + 1 if abs(s) > 1500 else 0
                if racha >= 4 or abs(s) > A.MATE - 500:
                    w = 1.0 if (s > 0) == blancas else 0.0
                    break
                A.mover(E, m)
                for x in faltan:
                    x.append(m)
            return w if a_blancas else 1 - w

        while 2 * len(pares) < partidas and not parar():
            sem, largo = int(rng.integers(2**31)), int(rng.integers(6, 9))
            r = [una(sem, largo, c) for c in (True, False)]     # misma apertura, dos colores
            if None not in r:
                pares.append(r)

    en_hilos(hilo)
    [p.terminate() for p in procesos]
    for r, d, t in zip((a, b or "sin red"), prof, tiempo):
        print(f"{r}: {1000 * np.mean(t):.2f} ms por jugada (el 99% por debajo de {1000 * np.percentile(t, 99):.1f}), "
              f"profundidad media {np.mean(d):.1f}")
    return resumen(pares)


if __name__ == "__main__":
    orden, *resto = sys.argv[1:] or [""]
    if orden == "jugar":
        jugar(float(resto[0]) if resto else 10)
    elif orden == "red":
        entrenar(resto[0] if resto else "nueva.npz", *map(int, resto[1:2]))
    elif orden == "examen":
        examen(*resto)
    elif orden == "reloj":
        duelo_reloj(resto[0], None if resto[1:2] in ([], ["-"]) else resto[1], *map(int, resto[2:3]))
    elif orden == "libro":
        duelo_reloj(resto[0], resto[0], *map(int, resto[1:2]), con_libro=True)
    elif orden == "duelo":
        duelo(resto[0], None if resto[1:2] in ([], ["-"]) else resto[1], *map(int, resto[2:3]))
    else:
        print(__doc__)
