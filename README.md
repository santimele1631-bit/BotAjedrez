# BotAjedrez

Un bot de ajedrez en Python con una pequeña red neuronal que aprendió jugando contra sí misma. Funciona en un portátil normal, sin tarjeta gráfica, y también en el navegador del móvil.

<img src="movil/captura.png" alt="La versión para el móvil: tablero, barra de ventaja y botones" width="300">

## Jugar

**[Guía paso a paso](GUIA.md)**: cómo instalarlo, cómo jugar y qué hacer si algo falla. En resumen:

**En Windows**, con [Python](https://www.python.org/downloads/) 3.12 o posterior instalado, descarga el proyecto y abre `jugar.bat`. La primera vez instala lo necesario y prepara el motor, así que tarda entre tres y cinco minutos.

**A mano:**

```
pip install -r requirements.txt
python jugar.py
```

Puedes elegir color, deshacer jugadas y poner cinco niveles: uno fácil para principiantes y cuatro fuertes, de 0,2 a 10 segundos por jugada. También puedes encender un libro de aperturas, que viene apagado.

**En el móvil:** descarga [`movil/ajedrez-movil.html`](movil/ajedrez-movil.html) y ábrelo en el navegador. Todo va dentro de ese archivo y el bot piensa en el propio teléfono. Lleva la red v4; para ponerle otra de 64 neuronas, usa `python movil/crear.py nueva.npz movil/ajedrez-movil.html`.

## Qué tal juega

Cada red nueva solo sustituye a la anterior si le gana un duelo de unas 1.000 partidas con el mismo tiempo por jugada y todo el margen de error por encima de cero.

| Red | Neuronas por bando | Elo medido contra Stockfish |
|---|---|---|
| v1 | 32 | 2446 ± 64 |
| v2 | 32 | 2512 ± 75 |
| v3 | 64 | 2542 ± 72 |
| **v4** (la actual, `red.npz`) | 64 | **2707 ± 72** |

El Elo se midió contra Stockfish con la fuerza limitada, a 0,3 segundos por jugada: 108 partidas la v3 y 102 la v4. Es una estimación y no equivale al Elo de una persona ni al de chess.com.

En el duelo directo, la v4 ganó a la v3 por 62,4 % en 1.004 partidas, unos +88 de Elo (entre +69 y +108). Es menos que la diferencia de la tabla, pero cabe dentro de sus márgenes, y el duelo es la medida más precisa de las dos.

Partidas contra los bots de chess.com, con hasta 10 segundos por jugada (la segunda contra Maximum la jugó la versión del navegador, más lenta, con 25; las siete últimas contra Magnus también son del navegador, con 10):

| Rival | Resultado |
|---|---|
| Master (2500) | [ganada](partida-master-1.pgn), [ganada](partida-master-2.pgn) |
| Magnus Carlsen, bot (2882) | [ganada](partida-magnus.pgn), [tablas](partida-magnus-2.pgn); con negras: [perdida](partida-magnus-3.pgn), [ganada](partida-magnus-4.pgn) y [otras seis](partidas-magnus-negras.pgn) (5 ganadas, 1 tablas) |
| Maximum (3200) | [tablas](partida-maximum.pgn), [ganada](partida-maximum-2.pgn) |
| GothamChess, bot (2500) | [perdida](partida-gothamchess.pgn) (v2), [perdida](partida-gothamchess-2.pgn) (v3), [tablas](partida-gothamchess-3.pgn) (v4), [ganada](partida-gothamchess-4.pgn) (v4), [perdida](partida-gothamchess-5.pgn) (v4, con negras) |

**Puntos débiles:** juzga mal algunos finales: a veces se cree mejor cuando son tablas, y en la partida 4 de la serie contra Magnus estuvo perdido unas 75 jugadas creyéndose solo un poco peor. Además, las cuatro derrotas llegaron por descuidar su rey. La v4 se entrenó para corregir esto último y ha mejorado, pero no del todo: dos de esas derrotas son suyas, las dos con negras.

## Libro de aperturas

`libro.txt` tiene 1.009 posiciones con las jugadas que Stockfish 19 da por buenas, hasta 0,25 peones peores que la mejor, y el bot elige una al azar. Sirve para que no juegue siempre lo mismo, no para que sea más fuerte: en 1.004 partidas de la misma red con libro contra sin libro quedó en 49,4 % (−4 de Elo, entre −21 y +12). Por eso viene apagado, y en el nivel fácil no se usa.

Las aperturas de partida están en `aperturas.txt`. Para rehacer el libro, con Stockfish en la variable `STOCKFISH` y `pip install chess`: `python libro.py 2000`.

## Cómo funciona

- **Búsqueda.** Mira unas 700.000 posiciones por segundo en un Intel i5-7200U con un solo núcleo. Usa alfa-beta con tabla de transposición, jugada nula y reducciones. Todo va compilado con [Numba](https://numba.pydata.org/).
- **Valoración.** Parte de unas tablas clásicas (PeSTO) y la red corrige esa nota. La red tiene 768 entradas (cada pieza en cada casilla) y 64 neuronas por bando, y se actualiza pieza a pieza en cada jugada.
- **Aprendizaje.** El bot jugó 72.864 partidas contra sí mismo, de las que se guardaron unos 6 millones de posiciones. La red aprende a predecir una mezcla de lo que calculó la búsqueda (90 %) y cómo acabó la partida (10 %).
- **Ataques al rey.** Para la v4 se añadieron unas 137.000 posiciones de ataque con la nota de Stockfish a toda fuerza. Así que la v4 ya no aprende solo de sus propias partidas.

## Entrenar tu propia red

```
python entrenar.py jugar 10                          # 10 minutos de partidas contra sí mismo
python entrenar.py red nueva.npz                     # entrena con todo lo que hay en datos/
python entrenar.py examen red.npz nueva.npz          # error en partidas que no ha visto
python entrenar.py reloj nueva.npz red.npz 1000      # duelo con el mismo tiempo por jugada
```

Si gana, copia `nueva.npz` como `red.npz`. Para parar sin perder lo hecho, crea un archivo llamado `PARAR` en la carpeta, y bórralo antes de seguir.

Las posiciones de ataque necesitan [Stockfish](https://stockfishchess.org/download/) y `pip install chess`: pon la ruta del programa en la variable de entorno `STOCKFISH` y usa `python ataques.py notas 40`.

## Archivos

| Archivo | Qué es |
|---|---|
| `ajedrez.py` | Reglas, valoración y búsqueda |
| `GUIA.md` | Cómo instalarlo y jugar |
| `jugar.py`, `jugar.bat` | La ventana para jugar |
| `entrenar.py` | Partidas contra sí mismo, entrenamiento y duelos |
| `ataques.py` | Posiciones de ataque con nota de Stockfish |
| `libro.py`, `libro.txt`, `aperturas.txt` | El libro de aperturas y cómo se fabrica |
| `prueba_ajedrez.py` | Pruebas del motor (`pip install chess`) |
| `movil/` | La versión para el navegador |
| `red*.npz` | Las redes, de la v1 a la v4 |
| `datos/`, `datos_ataque/` | Con lo que se entrenó |

Licencia [MIT](LICENSE): puedes usarlo y cambiarlo si conservas el aviso de autor. Hecho con ayuda de [Claude Code](https://claude.com/claude-code).
