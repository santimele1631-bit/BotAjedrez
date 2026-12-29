"""Mete una red en la página del móvil:  python movil/crear.py red_v4.npz movil/ajedrez-movil.html"""
import base64
import os
import sys

red, salida = sys.argv[1:3]
aqui = os.path.dirname(os.path.abspath(__file__))
os.environ["AJEDREZ_RED"] = os.path.abspath(red)
sys.path.insert(0, os.path.dirname(aqui))
import numpy as np

import ajedrez as A

if A.H != 64:
    sys.exit("La página está hecha para redes de 64 neuronas")
d = A.cargar_red()
partes = [np.concatenate([np.ravel(d[k]) for k in ("w1", "b1", "w2", "b2")]).astype("<f4")]
for z in (A.ZOB, A.ZENR, A.ZPASO, np.array([A.ZTURNO])):        # cada clave de 64 bits, en dos mitades
    z = np.ravel(z)
    partes += [(z & 0xFFFFFFFF).astype("<u4"), (z >> 32).astype("<i4")]
partes += [A.MGT.astype("<i2"), A.EGT.astype("<i2")]
datos = base64.b64encode(b"".join(x.tobytes() for x in partes)).decode()
with open(os.path.join(aqui, "plantilla.html"), encoding="utf8") as f:
    html = f.read().replace("@@DATOS@@", datos)
with open(os.path.join(os.path.dirname(aqui), "libro.txt"), encoding="utf8") as f:
    html = html.replace("@@LIBRO@@", f.read().strip("\n"))
with open(salida, "w", encoding="utf8", newline="\n") as f:
    f.write(html)
print(f"{salida}: {len(html) / 1e6:.2f} MB")
