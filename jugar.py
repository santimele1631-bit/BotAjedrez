"""Ventana para jugar contra el bot. Se abre con jugar.bat o con: python jugar.py"""
import queue
import threading
import tkinter as tk
from tkinter import ttk

import ajedrez as A
import libro

LADO = 72
CLARO, OSCURO, MARCA, ULTIMA = "#f0d9b5", "#b58863", "#6a994e", "#e9c46a"
DIBUJO = dict(zip(range(1, 7), "♟♞♝♜♛♚"))
NIVELES = {"Fácil": 0, "Rápido (0,2 s)": 0.2, "Normal (1 s)": 1, "Fuerte (3 s)": 3, "Muy fuerte (10 s)": 10}


class Ventana:
    def __init__(self, raiz):
        self.raiz = raiz
        raiz.title("Ajedrez con red neuronal")
        raiz.resizable(False, False)
        self.lienzo = tk.Canvas(raiz, width=8 * LADO, height=8 * LADO, highlightthickness=0)
        self.lienzo.grid(row=0, column=0, columnspan=5)
        self.lienzo.bind("<Button-1>", self.clic)
        self.texto = tk.StringVar(value="Preparando el motor…")
        ttk.Label(raiz, textvariable=self.texto, padding=8, font=("Segoe UI", 11)).grid(row=1, column=0, columnspan=5)
        self.nivel = ttk.Combobox(raiz, values=list(NIVELES), state="readonly", width=18)
        self.nivel.current(2)
        self.nivel.grid(row=2, column=0, padx=6, pady=8)
        self.botones = [ttk.Button(raiz, text=t, command=f) for t, f in (
            ("Jugar con blancas", lambda: self.nueva(0)),
            ("Jugar con negras", lambda: self.nueva(1)),
            ("Deshacer", self.deshacer))]
        for i, b in enumerate(self.botones):
            b.grid(row=2, column=i + 1, padx=4)
        self.con_libro = tk.BooleanVar(value=False)
        ttk.Checkbutton(raiz, text="Libro de aperturas", variable=self.con_libro).grid(row=2, column=4, padx=6)
        # E es la partida que se ve; X es la copia con la que piensa el bot en otro hilo
        self.red = A.cargar_red()
        self.E, self.X = A.crear(self.red, 4), A.crear(self.red, 20)
        self.libro = libro.cargar()
        self.humano, self.elegida, self.jugadas, self.fin = 0, None, [], False
        self.cola = queue.Queue()
        self.pintar()
        self.ocupar(True)
        threading.Thread(target=self.preparar, daemon=True).start()
        self.revisar()

    def preparar(self):
        A.pensar_tiempo(self.X, 0.1)
        self.cola.put(None)

    def revisar(self):
        """Recoge en el hilo de la ventana lo que terminan los otros hilos."""
        while not self.cola.empty():
            r = self.cola.get()
            self.ocupar(False)
            if r is None:
                self.nueva(0)
            else:
                m, s, d = r
                self.hacer(m)
                if not self.fin:
                    s = s if self.humano else -s       # siempre visto desde las blancas
                    self.texto.set(f"Te toca. El bot jugó {A.texto(m)} · "
                                   + (f"evaluación {s / 100:+.2f} · profundidad {d}" if d else "jugada de libro"))
        self.raiz.after(50, self.revisar)

    def ocupar(self, si):
        self.pensando = si
        for b in self.botones:
            b.state(["disabled" if si else "!disabled"])

    def nueva(self, humano):
        self.humano, self.elegida, self.jugadas, self.fin = humano, None, [], False
        A.poner_fen(self.E, A.INICIAL)
        self.X.m[A.TTB:] = 0
        self.texto.set("Te toca: juegas con blancas")
        self.pintar()
        self.turno_bot()

    def deshacer(self):
        for _ in range(min(len(self.jugadas), 2 if self.E.m[A.TURNO] == self.humano else 1)):
            A.deshacer(self.E)
            self.jugadas.pop()
        self.fin, self.elegida = False, None
        self.texto.set("Te toca")
        self.pintar()
        self.turno_bot()

    def turno_bot(self):
        if self.fin or self.E.m[A.TURNO] == self.humano:
            return
        self.ocupar(True)
        self.texto.set("El bot está pensando…")
        A.poner_fen(self.X, A.INICIAL)
        for m in self.jugadas:
            A.mover(self.X, m)
        seg = NIVELES[self.nivel.get()]
        # En Fácil no hay libro: ahí tiene que fallar
        m = seg and self.con_libro.get() and libro.consultar(self.libro, self.X)
        if m:
            self.raiz.after(400, lambda: self.cola.put((m, 0, 0)))
            return
        piensa = (lambda: A.pensar_tiempo(self.X, seg)) if seg else (lambda: A.pensar_facil(self.X))
        threading.Thread(target=lambda: self.cola.put([int(v) for v in piensa()]), daemon=True).start()

    def hacer(self, m):
        A.mover(self.E, m)
        self.jugadas.append(m)
        self.elegida = None
        f = A.final(self.E)
        if f:
            self.fin = True
            quien = {1.0: "Ganan las blancas", 0.0: "Ganan las negras", 0.5: "Tablas"}[f[0]]
            self.texto.set(f"{quien}: {f[1]}")
        self.pintar()

    def clic(self, ev):
        if self.pensando or self.fin or self.E.m[A.TURNO] != self.humano:
            return
        c, r = ev.x // LADO, 7 - ev.y // LADO
        if self.humano:
            c, r = 7 - c, 7 - r
        s = r * 16 + c
        ms = [m for m in A.legales(self.E) if m & 127 == self.elegida and (m >> 7) & 127 == s]
        if len(ms) > 1:
            self.coronar(ms)
        elif ms:
            self.hacer(ms[0])
            self.turno_bot()
        else:
            p = self.E.m[A.BD + s]
            self.elegida = s if p and p >> 3 == self.humano else None
            self.pintar()

    def coronar(self, ms):
        menu = tk.Menu(self.raiz, tearoff=0, font=("Segoe UI", 14))
        for m in ms:
            nombre = {5: "Dama", 4: "Torre", 3: "Alfil", 2: "Caballo"}[(m >> 14) & 7]
            menu.add_command(label=nombre, command=lambda m=m: (self.hacer(m), self.turno_bot()))
        menu.tk_popup(self.raiz.winfo_pointerx(), self.raiz.winfo_pointery())

    def pintar(self):
        z = self.lienzo
        z.delete("all")
        ultima = self.jugadas[-1] if self.jugadas else 0
        destinos = [(m >> 7) & 127 for m in A.legales(self.E) if m & 127 == self.elegida]
        for s in range(128):
            if s & 0x88:
                continue
            c, r = s & 7, s >> 4
            x, y = ((7 - c, r) if self.humano else (c, 7 - r))
            x, y = x * LADO, y * LADO
            color = CLARO if (c + r) & 1 else OSCURO
            if ultima and s in (ultima & 127, (ultima >> 7) & 127):
                color = ULTIMA
            if s == self.elegida:
                color = MARCA
            z.create_rectangle(x, y, x + LADO, y + LADO, fill=color, width=0)
            if y == 7 * LADO:
                z.create_text(x + LADO - 8, y + LADO - 9, text="abcdefgh"[c], font=("Segoe UI", 9), fill="#4a3728")
            if x == 0:
                z.create_text(8, y + 10, text=r + 1, font=("Segoe UI", 9), fill="#4a3728")
            p = int(self.E.m[A.BD + s])
            if p:
                cx, cy = x + LADO // 2, y + LADO // 2
                relleno, borde = ("#1c1c1c", "#d8d8d8") if p >> 3 else ("#ffffff", "#1c1c1c")
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    z.create_text(cx + dx, cy + dy, text=DIBUJO[p & 7], font=("Segoe UI Symbol", 40), fill=borde)
                z.create_text(cx, cy, text=DIBUJO[p & 7], font=("Segoe UI Symbol", 40), fill=relleno)
            if s in destinos:
                k = LADO // 2 - (8 if not p else 32)
                z.create_oval(x + k, y + k, x + LADO - k, y + LADO - k, width=0 if not p else 4,
                              fill=MARCA if not p else "", outline=MARCA)


if __name__ == "__main__":
    raiz = tk.Tk()
    Ventana(raiz)
    raiz.mainloop()
