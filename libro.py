"""Libro de aperturas: jugadas buenas ya calculadas para no empezar cada partida de cero.

  python libro.py 2500        fabrica libro.txt con 2.500 posiciones (pip install chess y Stockfish en la variable STOCKFISH)

Cada línea de libro.txt es: jugadas desde el principio > jugada:peso jugada:peso
"""
import os
import random

import ajedrez as A

LIBRO = os.path.join(A.AQUI, "libro.txt")
ENTRADA = os.path.join(A.AQUI, "aperturas.txt")
MARGEN = 25         # centipeones que puede perder como mucho una jugada del libro frente a la mejor
MEDIAS = 24         # hasta la jugada 12


def cargar(ruta=LIBRO):
    """{clave de la posición: [(jugada, peso)]}. Vale también si se llega con otro orden de jugadas."""
    libro = {}
    if not os.path.exists(ruta):
        return libro
    E, hechas = A.crear(None, 4), []
    legal = lambda t: next(m for m in A.legales(E) if A.texto(m) == t)
    with open(ruta, encoding="utf8") as f:
        for linea in f:
            camino, _, buenas = linea.partition(">")
            camino, n = camino.split(), 0
            while n < min(len(camino), len(hechas)) and camino[n] == hechas[n]:
                n += 1
            while len(hechas) > n:
                A.deshacer(E)
                hechas.pop()
            for t in camino[n:]:
                A.mover(E, legal(t))
                hechas.append(t)
            libro[int(E.m[A.HASH])] = [(legal(t), int(p)) for t, p in (x.split(":") for x in buenas.split())]
    return libro


def salidas(ruta=ENTRADA):
    """Las líneas de aperturas.txt como listas de jugadas, para empezar partidas de prueba."""
    import chess

    E, sale = A.crear(None, 4), []
    with open(ruta, encoding="utf8") as f:
        for linea in f:
            if linea.strip() and linea[0] != "#":
                A.poner_fen(E, A.INICIAL)
                b, ms = chess.Board(), []
                for san in linea.partition(":")[2].split():
                    u = b.push_san(san).uci()
                    ms.append(next(m for m in A.legales(E) if A.texto(m) == u))
                    A.mover(E, ms[-1])
                sale.append(ms)
    return sale


def consultar(libro, E):
    """Una jugada del libro para esta posición, o None. A igual calidad, no siempre la misma."""
    ms = A.legales(E)
    buenas = [x for x in libro.get(int(E.m[A.HASH]), ()) if x[0] in ms]
    return random.choices(*zip(*buenas))[0] if buenas else None


# ---------------------------------------------------------------- fabricarlo
def fabricar(cuantas, procesos=3):
    import heapq
    import json
    import math
    import queue
    import time
    from concurrent.futures import ThreadPoolExecutor

    import chess
    import chess.engine

    conocidas, fijas = {}, []                           # posición -> jugadas que hace la gente; líneas con !
    with open(ENTRADA, encoding="utf8") as f:
        for linea in f:
            if linea.strip() and linea[0] != "#":
                b = chess.Board()
                for san in linea.partition(":")[2].split():
                    m = b.parse_san(san)
                    conocidas.setdefault(b.epd(), set()).add(m.uci())
                    b.push(m)
                if linea[0] == "!":
                    fijas.append(tuple(m.uci() for m in b.move_stack))
    ruta_notas = LIBRO + ".notas"                       # lo ya analizado: si se corta, sigue por ahí
    notas = {}
    if os.path.exists(ruta_notas):
        with open(ruta_notas, encoding="utf8") as f:
            notas = dict(json.loads(x) for x in f)
    motores = queue.Queue()
    for _ in range(procesos):
        e = chess.engine.SimpleEngine.popen_uci(os.environ["STOCKFISH"])
        e.configure({"Threads": 1, "Hash": 64})
        motores.put(e)

    def analizar(camino):
        b = chess.Board()
        for u in camino:
            b.push_uci(u)
        clave = b.epd()
        if clave not in notas and not b.is_game_over():
            nodos = 6_000_000 if len(camino) < 2 else 1_500_000 if len(camino) < 7 else 500_000
            e = motores.get()
            mira = lambda ms, n, k: {r["pv"][0].uci(): r["score"].relative.score(mate_score=10000)
                                     for r in e.analyse(b, chess.engine.Limit(nodes=n), multipv=k, root_moves=ms, game=object())}
            r = mira(None, nodos, 5 if len(camino) < 2 else 4)
            faltan = [chess.Move.from_uci(u) for u in conocidas.get(clave, ()) if u not in r]
            if faltan:
                r |= mira(faltan, nodos // 4 * len(faltan), len(faltan))
            motores.put(e)
            notas[clave] = r
        return camino, clave, notas.get(clave, {})

    def buenas(clave, r, cuantas):
        mejor, gente = max(r.values()), conocidas.get(clave, ())
        pesos = {u: math.exp((s - mejor) / 15) * (3 if u in gente else 1) for u, s in r.items() if s >= mejor - MARGEN}
        return dict(sorted(pesos.items(), key=lambda x: -x[1])[:cuantas])

    # Primero lo más probable: una cola para cada color del bot, con la probabilidad de llegar a cada posición
    cola, vistas, libro, t0, guardadas = [(-1.0, bot, ()) for bot in (0, 1)], set(), {}, time.time(), len(notas)
    with ThreadPoolExecutor(procesos) as grupo, open(ruta_notas, "a", encoding="utf8") as salida:
        while cola and len(vistas) < cuantas:
            tanda = [heapq.heappop(cola) for _ in range(min(len(cola), 2 * procesos))]
            antes = set(notas)
            for (p, bot, _), (camino, clave, r) in zip(tanda, list(grupo.map(lambda x: analizar(x[2]), tanda))):
                if clave not in antes and r:
                    antes.add(clave)
                    salida.write(json.dumps([clave, r]) + "\n")
                if (bot, clave) in vistas or not r:
                    continue
                vistas.add((bot, clave))
                mejor, gente = max(r.values()), conocidas.get(clave, ())
                if len(camino) % 2 == bot:              # le toca al bot: solo jugadas buenas
                    libro[camino] = pesos = buenas(clave, r, 4 if len(camino) < 2 else 3)
                else:                                   # le toca al rival: lo razonable y lo conocido
                    pesos = {u: math.exp((s - mejor) / 40) * (3 if u in gente else 1) + 0.15 * (u in gente)
                             for u, s in r.items() if s >= mejor - 80 or u in gente}
                total = sum(pesos.values())
                if len(camino) + 1 < MEDIAS and abs(mejor) < 300:
                    for u, w in pesos.items():
                        heapq.heappush(cola, (p * w / total, bot, camino + (u,)))
            salida.flush()
            if len(vistas) % 60 < 2 * procesos:
                print(f"{len(vistas)} de {cuantas} posiciones, {time.time() - t0:.0f} s", flush=True)
        for camino in [f[:n] for f in fijas for n in range(len(f))]:
            nueva = len(notas)
            _, clave, r = analizar(camino)
            if len(notas) > nueva:
                salida.write(json.dumps([clave, r]) + "\n")
            if (len(camino) % 2, clave) not in vistas:
                vistas.add((len(camino) % 2, clave))
                libro[camino] = buenas(clave, r, 3)
    while not motores.empty():
        motores.get().quit()
    with open(LIBRO, "w", encoding="utf8", newline="\n") as f:
        for camino, pesos in sorted(libro.items()):
            total = sum(pesos.values())
            f.write(" ".join(camino) + " > " + " ".join(f"{u}:{max(1, round(100 * w / total))}" for u, w in pesos.items()) + "\n")
    print(f"{LIBRO}: {len(libro)} posiciones del bot, {len(notas) - guardadas} analizadas ahora, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    import sys

    fabricar(int(sys.argv[1]) if sys.argv[1:] else 2500)
