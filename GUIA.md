# Guía: instalar el bot y jugar contra él

- [Instalar en Windows](#instalar-en-windows)
- [Instalar en Mac o Linux](#instalar-en-mac-o-linux)
- [Jugar en el ordenador](#jugar-en-el-ordenador)
- [Jugar en el móvil](#jugar-en-el-móvil)
- [Si algo falla](#si-algo-falla)
- [Desinstalar](#desinstalar)

## Instalar en Windows

Necesitas Windows de 64 bits, **Python 3.12 o posterior**, unos 500 MB libres e internet la primera vez.

**1. Instala Python.** Descarga [Python 3.12 para Windows](https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe), la versión con la que está probado el bot. En la primera pantalla del instalador, marca **Add python.exe to PATH** antes de pulsar **Install Now**. Si ya tienes Python 3.12 o posterior, pasa al paso 2.

**2. Descarga el bot.** Baja [el proyecto en un ZIP](https://github.com/santimele1631-bit/BotAjedrez/archive/refs/heads/main.zip) (unos 130 MB, casi todo partidas de entrenamiento).

**3. Descomprímelo.** Haz clic derecho en el ZIP y elige **Extraer todo**. No abras el bot desde dentro del ZIP, porque no encontraría sus archivos.

**4. Abre `jugar.bat`** con doble clic, dentro de la carpeta `BotAjedrez-main`. Si Windows avisa de que protegió tu PC, es porque el archivo viene de internet: pulsa **Más información** y luego **Ejecutar de todas formas**.

### La primera vez tarda

Se abre una ventana negra con texto y el tablero no aparece enseguida. No la cierres. En un portátil modesto (Intel i5-7200U) tardó entre tres y cinco minutos:

| Qué hace | Primera vez | Las siguientes |
|---|---|---|
| Descargar e instalar lo necesario | 2 o 3 minutos, según tu conexión | nada |
| Compilar el motor (traducirlo a código rápido para tu procesador) | minuto y medio | nada |
| Abrir la ventana del juego | | unos 5 segundos |

Después de la primera vez ya no necesita internet.

### Qué se instala

[`requirements.txt`](requirements.txt) lleva las versiones exactas con las que está probado: `numba` 0.68.1, `numpy` 2.5.5 y `llvmlite` 0.50.0. Van en una carpeta aparte, `ajedrez-venv`, dentro de tu carpeta de usuario, y no tocan el resto de tu Python.

## Instalar en Mac o Linux

`jugar.bat` es solo para Windows. En estos sistemas el bot **no se ha probado todavía**, pero las librerías que necesita sí existen para ellos:

| Sistema | ¿Se pueden instalar las librerías? |
|---|---|
| Linux | Sí, con Python de 3.12 a 3.15 |
| Mac con chip Apple (M1 o posterior) | Sí, con Python de 3.12 a 3.15 |
| Mac con procesador Intel | No. Usa la [versión para el navegador](#jugar-en-el-móvil) |

Para intentarlo, en una terminal:

```
git clone https://github.com/santimele1631-bit/BotAjedrez.git
cd BotAjedrez
python3 -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/python jugar.py
```

Si dice que falta `tkinter`, en Ubuntu o Debian se instala con `sudo apt install python3-tk`. Las piezas pueden verse distintas, porque el dibujo depende de las letras del sistema.

## Jugar en el ordenador

<img src="captura.png" alt="La ventana del juego: el tablero, el mensaje de turno, el nivel y los botones" width="420">

1. Espera a que debajo del tablero ponga «Te toca».
2. Elige el **nivel** en la lista de abajo a la izquierda. Al abrirse está en Normal; si estás empezando, pon Fácil. Puedes cambiarlo en mitad de la partida.
3. Pulsa **Jugar con blancas** o **Jugar con negras** para empezar. Con negras, el bot mueve primero y el tablero se gira.
4. Para mover, haz clic en tu pieza y luego en la casilla de destino. Los puntos verdes marcan adónde puede ir.
5. Si quieres más variedad, marca **Libro de aperturas**: el bot empieza con jugadas ya estudiadas y no siempre las mismas. Al abrirse está apagado, y en Fácil no se usa. En el móvil también está.

### Qué nivel elegir

**Si eres principiante, elige Fácil.** Contesta al momento, solo mira tu respuesta inmediata y se equivoca a propósito, así que a veces se deja piezas. Eso sí, si puede dar mate en una jugada, lo da.

En los demás niveles juega lo mejor que sabe, y lo que cambia es el tiempo que piensa. Cuanto más piensa, más jugadas hacia delante calcula. Estas son, más o menos, las que calculó en la primera jugada de una partida:

| Nivel | Piensa | Calcula |
|---|---|---|
| **Fácil** | nada | 2 jugadas, y con errores |
| **Rápido** | 0,2 segundos | 10 jugadas |
| **Normal** | 1 segundo | 13 jugadas |
| **Fuerte** | 3 segundos | 15 jugadas |
| **Muy fuerte** | 10 segundos | 19 jugadas |

El salto de Fácil a Rápido es muy grande: hasta en Rápido el bot es muy fuerte. Para aprender, usa **Deshacer**: retira tu última jugada y la respuesta del bot, y puedes probar otra cosa las veces que quieras.

### Jugadas especiales

- **Enroque:** mueve el rey dos casillas hacia la torre.
- **Coronar un peón:** al llegar a la última fila sale un menú para elegir la pieza.
- **Captura al paso:** mueve el peón a la casilla marcada, como en cualquier otra captura.

### Qué significa el mensaje de abajo

Después de cada jugada del bot verás algo como «El bot jugó g8f6 · evaluación +0.35 · profundidad 14»:

- **g8f6** es la jugada: de la casilla g8 a la f6.
- **Evaluación** es quién va mejor según el bot, medido en peones. Con `+` van mejor las blancas y con `-`, las negras.
- **Profundidad** es cuántas jugadas hacia delante ha calculado, contando las de los dos bandos.

La partida acaba sola en jaque mate o en tablas. La ventana no guarda las partidas: si la cierras, se pierde la que estabas jugando.

## Jugar en el móvil

1. Abre [`ajedrez-movil.html`](movil/ajedrez-movil.html) en GitHub y pulsa el botón de descargar.
2. Abre el archivo descargado con el navegador, por ejemplo Chrome.

No hay que instalar nada, y una vez descargado funciona sin conexión. Se juega igual que en el ordenador, tocando la pieza y luego la casilla. Además tiene **Copiar partida**, para pegarla en el análisis de chess.com o de Lichess. Lleva la misma red que en el ordenador, la v4, pero el navegador calcula menos posiciones por segundo, así que en los niveles con tiempo juega algo peor.

## Si algo falla

| Qué pasa | Qué hacer |
|---|---|
| «Necesitas Python 3.12 o posterior», `"python" no se reconoce como un comando` o un aviso de Microsoft Store | Falta Python, es antiguo o no está en el PATH. Ejecuta el instalador del paso 1 y marca **Add python.exe to PATH**. |
| «Faltan archivos» | Has abierto `jugar.bat` desde dentro del ZIP. Extráelo todo primero. |
| «No se ha podido instalar» o `No matching distribution found` | Casi siempre es la conexión: compruébala y abre `jugar.bat` otra vez. Si sigue igual, usa Python 3.12. |
| La ventana negra dice «Abriendo el ajedrez» y no aparece nada | La primera vez es normal durante uno o dos minutos: está compilando. |
| Funcionaba y dejó de abrirse después de cambiar o quitar Python | Borra la carpeta `ajedrez-venv` de tu carpeta de usuario y abre `jugar.bat`: lo instala todo de nuevo. |
| No puedo mover | Mira si pone «El bot está pensando…». Si te toca y no salen puntos verdes, esa pieza no tiene jugadas legales, por ejemplo porque estás en jaque. |

Si no se arregla, [abre una incidencia](https://github.com/santimele1631-bit/BotAjedrez/issues) y copia el mensaje de error.

## Desinstalar

Borra la carpeta del bot y la carpeta `ajedrez-venv` que está en tu carpeta de usuario (`C:\Users\tu-nombre`).
