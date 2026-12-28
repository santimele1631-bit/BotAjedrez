"""Posiciones de ataque al rey con la nota de Stockfish a toda fuerza (sin límite de Elo).

  python ataques.py prueba 1000     comprueba signo, escala y nodos con pocas posiciones; no guarda nada para entrenar
  python ataques.py notas 40        puntúa posiciones durante 40 minutos y las guarda en datos_ataque/
La ruta de Stockfish va en la variable de entorno STOCKFISH.
"""
import glob
import os
import sys
import threading
import time

import chess
import chess.engine
import chess.pgn
import numpy as np

import ajedrez as A
import entrenar as T

SALIDA = os.path.join(A.AQUI, "datos_ataque")
TOPE = 1500         # mates y ventajas enormes: el mismo límite que las notas de nuestras partidas
TIPOS = "escudo roto", "columna abierta", "enroques opuestos"


# ---------------------------------------------------------------- buscar posiciones
def tableros(P):
    """(n, color, tipo de pieza, fila, columna)"""
    t = np.zeros((len(P), T.VACIO + 1), bool)
    np.put_along_axis(t, P.astype(np.int64), True, 1)
    return t[:, :T.VACIO].reshape(-1, 2, 6, 8, 8)


def peligro(t):
    """Para cada color, qué señales de rey en peligro hay: (n, color, señal). No mira quién va ganando."""
    n = len(t)
    k = np.arange(n)
    sale = np.zeros((n, 2, 3), bool)
    reyes = [np.divmod(t[:, c, 5].reshape(n, 64).argmax(1), 8) for c in range(2)]
    for c in range(2):
        fila, col = reyes[c]
        rival = t[:, 1 - c]
        fuerza = rival[:, 4].any((1, 2)) & (rival[:, 1:4].sum((1, 2, 3)) >= 2)      # dama y dos piezas más
        p = np.pad(t[:, c, 0], ((0, 0), (2, 2), (1, 1)))
        delante = 1 if c == 0 else -1
        escudo = sum(p[k, fila + 2 + delante * a, col + 1 + b].astype(int) for a in (1, 2) for b in (-1, 0, 1))
        sin_peon = ~np.pad(t[:, c, 0].any(1), ((0, 0), (1, 1)), constant_values=True)
        pesada = np.pad((rival[:, 3] | rival[:, 4]).any(1), ((0, 0), (1, 1)))
        abierta = sum((sin_peon & pesada)[k, col + 1 + b].astype(int) for b in (-1, 0, 1)) > 0
        sale[:, c, 0] = fuerza & (escudo <= 1)
        sale[:, c, 1] = fuerza & abierta
        opuestos = ((col >= 5) & (reyes[1 - c][1] <= 2)) | ((col <= 2) & (reyes[1 - c][1] >= 5))
        en_casa = (fila == (0 if c == 0 else 7)) & (reyes[1 - c][0] == (7 if c == 0 else 0))
        sale[:, c, 2] = fuerza & opuestos & en_casa
    return sale


def tabla(P, turno):
    b = chess.Board(None)
    for f in P[P < T.VACIO]:
        c, t, q = np.unravel_index(int(f), (2, 6, 64))
        b.set_piece_at(int(q), chess.Piece(int(t) + 1, bool(c == 0)))
    b.turn = bool(turno == 0)
    return b


def piezas(b):
    f = sorted(((not p.color) * 384 + (p.piece_type - 1) * 64 + q) for q, p in b.piece_map().items())
    return np.array(f + [T.VACIO] * (32 - len(f)), np.int16)


def de_partidas(cuantas, rng, ataque=True):
    """Posiciones de las partidas propias, con reyes en peligro o (ataque=False) corrientes. origen: archivo y sitio."""
    sale = []
    rutas = sorted(glob.glob(os.path.join(T.DATOS, "*.npz")))
    for a, ruta in enumerate(rutas):
        with np.load(ruta) as d:
            q = np.sort(rng.choice(len(d["info"]), min(len(d["info"]), 100000), replace=False))
            P, I = d["piezas"][q], d["info"][q]
        s = peligro(tableros(P)).any(1)
        vale = np.flatnonzero((s.any(1) == ataque) & (abs(I[:, 1]) <= 700))
        # Las tres señales por igual, que si no casi todo serían escudos rotos
        grupos = [vale[s[vale, k]] for k in range(3)] if ataque else [vale]
        for g in grupos:
            for j in rng.choice(g, min(len(g), cuantas // len(rutas) // len(grupos) + 1), replace=False):
                sale.append((P[j], I[j, 0], I[j, 1], a * 10**8 + int(q[j])))
    rng.shuffle(sale)
    return sale


def de_derrotas(cuantas, rng):
    """Las partidas perdidas contra GothamChess, con 0 a 4 jugadas al azar desde cada momento."""
    sale, vistas = [], set()
    linea = []
    for i, ruta in enumerate(sorted(glob.glob(os.path.join(A.AQUI, "partida-gothamchess*.pgn")))):
        b = chess.Board()
        with open(ruta, encoding="utf8") as f:
            for n, m in enumerate(chess.pgn.read_game(f).mainline_moves()):
                b.push(m)
                if 12 <= n <= 70:
                    linea.append((b.copy(stack=False), -(i * 1000 + n) - 1))
    for _ in range(cuantas * 20):
        if len(sale) >= cuantas or not linea:
            break
        b, origen = linea[rng.integers(len(linea))]
        b = b.copy()
        for _ in range(rng.integers(0, 5)):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(ms[rng.integers(len(ms))])
        P = piezas(b)
        clave = P.tobytes() + bytes([b.turn])
        if clave in vistas or not peligro(tableros(P[None])).any():
            continue
        vistas.add(clave)
        sale.append((P, 0 if b.turn else 1, 0, origen))
    return sale


# ---------------------------------------------------------------- notas de Stockfish
def puntuar(lista, nodos, fin=None, procesos=4):
    """[(P, turno, nuestra nota, origen)] -> filas (índice, nota de Stockfish en centipeones para quien mueve).

    Descarta jaques, posiciones imposibles y aquellas cuya mejor jugada es captura o coronación.
    """
    sale, paro = [], {"jaque": 0, "captura": 0, "imposible": 0}
    turno = iter(range(len(lista)))
    cerrojo = threading.Lock()

    def hilo():
        sf = chess.engine.SimpleEngine.popen_uci(os.environ["STOCKFISH"])
        sf.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": False, "Skill Level": 20})
        while (not fin or time.time() < fin) and not T.parar():
            with cerrojo:
                i = next(turno, None)
            if i is None:
                break
            b = tabla(lista[i][0], lista[i][1])
            if not b.is_valid() or b.is_game_over():
                paro["imposible"] += 1
            elif b.is_check():
                paro["jaque"] += 1
            else:
                r = sf.analyse(b, chess.engine.Limit(nodes=nodos), game=i)      # game=i: memoria limpia cada vez
                m = r["pv"][0]
                if b.is_capture(m) or m.promotion:
                    paro["captura"] += 1
                else:
                    sale.append((i, r["score"].pov(b.turn).score(mate_score=100000)))
        sf.quit()

    hs = [threading.Thread(target=hilo) for _ in range(procesos)]
    [h.start() for h in hs]
    [h.join() for h in hs]
    return np.array(sorted(sale), np.int64).reshape(-1, 2), paro


def ajustar(sf, nuestra):
    """Factor que pasa los centipeones de Stockfish a los nuestros: iguala cuánto se reparten las dos notas.

    Buscar el menor error encogería las notas altas, porque las dos llevan su propio ruido.
    """
    q = (abs(sf) < 1500) & (abs(nuestra) < 650)
    return float(nuestra[q].std() / sf[q].std())


def convertir(sf, k):
    return np.clip(np.round(k * sf), -TOPE, TOPE).astype(np.int16)


def ventaja_atacante(P, turno, nota):
    """Nota vista por quien ataca al rey en peligro; nan si los dos reyes lo están."""
    s = peligro(tableros(P)).any(2)
    uno = s[:, 0] != s[:, 1]
    atacante = np.where(s[:, 0], 1, 0)          # rey blanco en peligro: ataca el negro (1)
    return np.where(uno, np.where(turno == atacante, nota, -nota), np.nan)


def escala():
    """El factor que midió la prueba; sin él no se puntúa nada."""
    with np.load(os.path.join(SALIDA, "escala.npz")) as d:
        return float(d["k"])


def columnas(lista, filas):
    P, turno, nuestra, origen = (np.array([lista[i][c] for i in filas[:, 0]]) for c in range(4))
    return P, turno, nuestra, origen


def prueba(n=1000, nodos=10000):
    rng = np.random.default_rng()
    ok = True

    def mira(texto, bien):
        nonlocal ok
        ok &= bool(bien)
        print(("BIEN  " if bien else "MAL   ") + texto, flush=True)

    # 1. Ida y vuelta: nuestra posición -> tablero de chess -> nuestra posición
    corrientes = de_partidas(n, rng, ataque=False)[:n]
    ataque = de_partidas(int(n * 0.8), rng)[:int(n * 0.8)] + de_derrotas(n - int(n * 0.8), rng)
    mira(f"{len(ataque)} ataques y {len(corrientes)} corrientes se convierten sin cambiar una pieza",
         all((np.sort(x[0]) == np.sort(piezas(tabla(x[0], x[1])))).all() for x in ataque + corrientes))

    # 2. Signo en posiciones claras: dama de más y torre de menos, moviendo cada bando
    E = A.crear(A.cargar_red(), 15)
    claras = []
    for fen, blancas_mejor in (("3k4/ppp5/8/8/8/8/PPP2Q2/3K4", 1), ("3k4/ppp2q2/8/8/8/8/PPP5/3K4", -1),
                               ("r2k4/ppp5/8/8/8/8/PPP5/3K4", -1), ("3k4/ppp5/8/8/8/8/PPP5/R2K4", 1)):
        for t in "wb":
            b = chess.Board(f"{fen} {t} - - 0 1")
            claras.append((piezas(b), 0 if b.turn else 1, blancas_mejor * (1 if b.turn else -1), 0))
    f, _ = puntuar(claras, nodos)
    signos = [np.sign(v) == claras[i][2] for i, v in f]
    nuestros = []
    for P, t, bueno, _ in claras:
        A.poner_fen(E, tabla(P, t).fen())
        nuestros.append(np.sign(A.evaluar(E)) == bueno)
    mira(f"signo en {len(f)} posiciones claras: Stockfish {sum(signos)}/{len(f)}, nuestra red {sum(nuestros)}/{len(claras)}",
         len(f) >= 4 and all(signos) and all(nuestros))

    # 3. Escala y signo en posiciones corrientes, donde nuestras notas son de fiar
    f, paro = puntuar(corrientes, nodos)
    P, turno, nuestra, _ = columnas(corrientes, f)
    k = ajustar(f[:, 1], nuestra)
    nota = convertir(f[:, 1], k)
    r = np.corrcoef(T.sig(nota / A.ESCALA), T.sig(nuestra / A.ESCALA))[0, 1]
    clara = (abs(nota) > 150) & (abs(nuestra) > 150)
    igual = np.mean(np.sign(nota[clara]) == np.sign(nuestra[clara]))
    print(f"corrientes: {len(f)} con nota, descartadas {paro}; factor {k:.2f}")
    mira(f"las notas van juntas: correlación {r:.2f}; mismo signo en {igual:.1%} de {clara.sum()} claras", r > 0.7 and igual > 0.9)
    for c in (0, 1):
        q = turno == c
        rc = np.corrcoef(T.sig(nota[q] / A.ESCALA), T.sig(nuestra[q] / A.ESCALA))[0, 1]
        mira(f"  mueven {'negras' if c else 'blancas'}: {q.sum()} posiciones, correlación {rc:.2f}", rc > 0.7)
    for a, b in ((-700, -300), (-300, -100), (-100, 100), (100, 300), (300, 700)):
        q = (nuestra >= a) & (nuestra < b)
        if q.any():
            print(f"  nuestra nota {a:5d} a {b:4d}: la nuestra {nuestra[q].mean():6.0f}, Stockfish convertida {np.median(nota[q]):6.0f} (n={q.sum()})")

    for a, b in ((-700, -300), (-300, -100), (-100, 100), (100, 300), (300, 700)):
        q = (nota >= a) & (nota < b) & (abs(nuestra) < 650)
        if q.any():
            print(f"  Stockfish {a:5d} a {b:4d}: Stockfish convertida {nota[q].mean():6.0f}, la nuestra {nuestra[q].mean():6.0f} (n={q.sum()})")

    corriente = np.mean((T.sig(nota / A.ESCALA) - T.sig(nuestra / A.ESCALA)) ** 2)

    # 4. Los ataques
    t0 = time.time()
    f, paro = puntuar(ataque, nodos)
    ritmo = len(ataque) / (time.time() - t0)
    P, turno, nuestra, origen = columnas(ataque, f)
    nota = convertir(f[:, 1], k)
    s = peligro(tableros(P)).any(1)
    print(f"ataques: {len(f)} con nota, descartados {paro}; {ritmo:.0f} por segundo; {(origen < 0).sum()} de las derrotas; "
          + ", ".join(f"{t} {s[:, i].mean():.0%}" for i, t in enumerate(TIPOS)))
    print(f"  mates: {(abs(f[:, 1]) > 90000).sum()}; al límite de {TOPE}: {(abs(nota) == TOPE).sum()}")
    mira(f"ninguna nota pasa de {TOPE}", abs(nota).max() <= TOPE)
    v = ventaja_atacante(P, turno, nota)
    for texto, g in (("funciona", v > 300), ("parejo", abs(v) < 40), ("no funciona", v < -300)):
        for i in np.flatnonzero(g & (origen >= 0))[:2]:
            print(f"  ejemplo, el ataque {texto}: {tabla(P[i], turno[i]).fen()} | para quien mueve: Stockfish {nota[i]}, la nuestra {nuestra[i]}")
    v = v[~np.isnan(v)]
    print(f"  con un solo rey en peligro ({len(v)}): el ataque funciona (>150) {np.mean(v > 150):.0%}, "
          f"parejo {np.mean(abs(v) <= 150):.0%}, no funciona (<-150) {np.mean(v < -150):.0%}")
    q = origen >= 0
    print(f"  error de nuestra red frente a Stockfish: corrientes {corriente:.4f}, ataques {np.mean((T.sig(nota[q] / A.ESCALA) - T.sig(nuestra[q] / A.ESCALA)) ** 2):.4f}")

    # 5. Cuántos nodos hacen falta: contra una nota mucho más profunda
    pocas = [ataque[i] for i in f[:: max(1, len(f) // 80), 0]]
    ref = dict(puntuar(pocas, 400000)[0])
    for nd in (5000, 10000, 20000):
        t0 = time.time()
        g = dict(puntuar(pocas, nd)[0])
        ritmo = len(pocas) / (time.time() - t0)
        c = [i for i in g if i in ref]
        x, y = (T.sig(convertir(np.array([z[i] for i in c]), k) / A.ESCALA) for z in (g, ref))
        print(f"  {nd:6d} nodos: diferencia media {np.mean(abs(x - y)):.3f} (en probabilidad), {ritmo:.0f} por segundo")
    if ok:
        os.makedirs(SALIDA, exist_ok=True)
        np.savez(os.path.join(SALIDA, "escala.npz"), k=k)
    print("TODO BIEN" if ok else "HAY FALLOS: no se guarda la escala y no se puede puntuar")
    return ok


def notas(minutos, nodos=10000):
    k = escala()
    rng = np.random.default_rng()
    lista = de_partidas(400000, rng) + de_derrotas(20000, rng)
    rng.shuffle(lista)
    print(f"{len(lista)} posiciones de ataque para puntuar", flush=True)
    f, paro = puntuar(lista, nodos, time.time() + minutos * 60)
    if not len(f):
        return
    P, turno, nuestra, origen = columnas(lista, f)
    nota = convertir(f[:, 1], k)
    v = ventaja_atacante(P, turno, nota)
    v = v[~np.isnan(v)]
    ruta = os.path.join(SALIDA, f"ataques-{int(time.time())}.npz")
    np.savez_compressed(ruta, piezas=P.astype(np.int16), info=np.stack([turno, nota], 1).astype(np.int16), origen=origen)
    print(f"{len(f)} notas de Stockfish ({(origen < 0).sum()} de las derrotas), descartadas {paro}; el ataque funciona "
          f"{np.mean(v > 150):.0%}, parejo {np.mean(abs(v) <= 150):.0%}, no funciona {np.mean(v < -150):.0%} -> {ruta}", flush=True)


if __name__ == "__main__":
    orden, *resto = sys.argv[1:] or [""]
    if orden == "prueba":
        sys.exit(not prueba(*map(int, resto[:2])))
    elif orden == "notas":
        notas(float(resto[0]), *map(int, resto[1:2]))
    else:
        print(__doc__)
