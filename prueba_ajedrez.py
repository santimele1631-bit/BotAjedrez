"""Comprobaciones del motor. Compara las reglas con python-chess (pip install chess)."""
import random
import sys
import time

import chess
import numpy as np

import ajedrez as A
import libro

PERFT = [
    (A.INICIAL, 5, 4865609),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487),
]
TACTICAS = [   # posición, jugada ganadora
    ("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "d1d8"),
    ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7"),
    ("2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1", "g3g6"),
    ("8/7p/5k2/5p2/p1p2P2/Pr1pPK2/1P1R3P/8 b - - 0 1", "b3b2"),
    ("5rk1/1ppb3p/p1pb4/6q1/3P1p1r/2P1R2P/PP1BQ1P1/5RKN w - - 0 1", "e3g3"),
]


def reglas():
    E = A.crear()
    for fen, d, bien in PERFT:
        A.poner_fen(E, fen)
        t = time.time()
        n = A.perft(E, d)
        print("perft", d, n, "bien" if n == bien else f"MAL, debía ser {bien}", f"{time.time() - t:.1f}s")
        assert n == bien


def al_azar(partidas=40):
    """Partidas al azar: jugadas legales, finales, estado incremental y capa oculta de la red."""
    rng = np.random.default_rng(1)
    red = dict(w1=rng.normal(0, .1, (768, A.H)), b1=rng.normal(0, .1, A.H), w2=rng.normal(0, .5, (2, A.H)), b2=[0.1])
    E, F = A.crear(red, 10), A.crear(red, 10)
    random.seed(1)
    for _ in range(partidas):
        b = chess.Board()
        A.poner_fen(E, A.INICIAL)
        while True:
            ml = A.legales(E)
            assert sorted(map(A.texto, ml)) == sorted(m.uci() for m in b.legal_moves), b.fen()
            f = A.final(E)
            fin = b.is_game_over() or b.halfmove_clock >= 100 or b.is_repetition(3)
            assert (f is not None) == fin or b.is_insufficient_material(), (b.fen(), f)
            A.poner_fen(F, b.fen(en_passant="legal"))
            sp = E.m[A.SP]
            assert (E.m[[A.MG, A.EG, A.FASE, A.ENROQUE]] == F.m[[A.MG, A.EG, A.FASE, A.ENROQUE]]).all()
            assert np.allclose(E.f[A.ACC + 2 * A.H * sp:][:2 * A.H], F.f[A.ACC:][:2 * A.H], atol=1e-3)
            if fin or f:
                break
            m = random.choice(ml)
            A.mover(E, m)
            b.push_uci(A.texto(m))
    print("partidas al azar: bien")


def tacticas():
    for nombre, red in (("tablas", None), ("con red", A.cargar_red())):
        if nombre == "con red" and red is None:
            continue
        E = A.crear(red)
        ok = 0
        for fen, bien in TACTICAS:
            A.poner_fen(E, fen)
            m, s, d = A.pensar_tiempo(E, 3)
            ok += A.texto(m) == bien
            print(f"  {A.texto(m)} (esperada {bien}) punt {s} prof {d}")
        A.poner_fen(E, "r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 1")
        E.m[A.TTB:] = 0
        t = time.time()
        _, s, d = A.pensar(E, 1 << 60, 11)
        t = time.time() - t
        print(f"{nombre}: {ok}/{len(TACTICAS)} tácticas; prof {d} en {t:.1f}s, {E.m[A.NODOS] / t / 1e3:.0f} mil nodos/s")


def facil(partidas=10):
    """El nivel fácil hace jugadas legales, no pierde su turno ni deja huella y siempre ve el mate en una."""
    E = A.crear(A.cargar_red(), 16)
    A.poner_fen(E, TACTICAS[0][0])
    assert all(A.texto(A.pensar_facil(E)[0]) == TACTICAS[0][1] for _ in range(50))
    for _ in range(partidas):
        A.poner_fen(E, A.INICIAL)
        while not A.final(E):
            antes = E.m[A.BD:A.BD + 128].copy(), A.evaluar(E)
            m = A.pensar_facil(E)[0]
            assert m in A.legales(E) and (E.m[A.BD:A.BD + 128] == antes[0]).all() and abs(A.evaluar(E) - antes[1]) <= 1
            A.mover(E, m)
    print("nivel fácil: bien")


def aperturas(partidas=200):
    """El libro solo da jugadas legales, también si se llega a la posición por otro orden, y fuera de él calla."""
    l, E = libro.cargar(), A.crear(None, 4)
    assert len(l) > 500
    usadas = 0
    for i in range(partidas):               # i % 2: el color del bot; el rival juega al azar o por el libro
        A.poner_fen(E, A.INICIAL)
        for n in range(30):
            ms = A.legales(E)
            m = libro.consultar(l, E)
            assert m is None or m in ms
            usadas += m is not None and n % 2 == i % 2
            if m is None and n % 2 == i % 2:
                break
            A.mover(E, m if m is not None and random.random() < 0.8 else random.choice(ms))
    lleno = []
    for orden in ("d2d4 d7d5 g1f3", "g1f3 d7d5 d2d4"):
        A.poner_fen(E, A.INICIAL)
        for t in orden.split():
            A.mover(E, next(m for m in A.legales(E) if A.texto(m) == t))
        lleno.append(l.get(int(E.m[A.HASH])))
    assert lleno[0] and lleno[0] == lleno[1]
    A.poner_fen(E, TACTICAS[0][0])
    assert libro.consultar(l, E) is None and libro.consultar({}, E) is None
    print(f"libro: bien, {len(l)} posiciones, {usadas / partidas:.1f} jugadas de libro por partida")


if __name__ == "__main__":
    # sin argumentos lo prueba todo; con nombres, solo esas partes
    for f in sys.argv[1:] or ("reglas", "al_azar", "facil", "aperturas", "tacticas"):
        globals()[f]()
