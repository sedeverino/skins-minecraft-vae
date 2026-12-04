"""
Operaciones sobre una skin a nivel de pixeles: decodificar, canonicalizar,
hashear, calcular la condicion y posprocesar lo generado.

Es la unica implementacion de esas reglas en todo el pipeline: el paso 1 deduplica
y splitea con las de aca, el paso 2 arma la condicion con las de aca, el paso 4
mide la fidelidad de `is_slim` con las de aca y la app posprocesa con las de aca
(copiadas a `prod/utils.py`). Si la regla de `is_slim` se calcula en dos lugares,
tarde o temprano se separan y las metricas del paso 4 dejan de medir lo que dicen.

El modulo es de numpy y Pillow: no importa torch. La frontera con los tensores
vive en `model_utils.py`.

Convencion: una skin es un array `(64, 64, 4)` de `uint8` en orden HWC y RGBA,
o --cuando viene del decoder-- de `float` en 0-1. Las funciones que leen el alfa
aceptan las dos cosas y normalizan adentro, para que la regla sea literalmente la
misma sobre una skin real y sobre una generada.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image

import config

# ---------------------------------------------------------------------------
# Decodificar y validar
# ---------------------------------------------------------------------------


def validar_skin(img: np.ndarray) -> None:
    """Aborta si `img` no es una skin de 64x64 RGBA."""
    esperada = (config.ALTO, config.ANCHO, config.CANALES)
    if img.shape != esperada:
        raise ValueError(f"se esperaba una skin {esperada} (HWC, RGBA) y llego {img.shape}")


def decodificar_png(datos: bytes) -> np.ndarray:
    """Decodifica los bytes de un PNG a `(64, 64, 4)` uint8 RGBA.

    Levanta `ValueError` si no se puede leer, si no mide 64x64 --incluida la skin
    vieja de 64x32-- o si no tiene canal alfa recuperable. `convert("RGBA")` cubre
    los PNG indexados o en escala de grises, que el dataset tambien trae.
    """
    try:
        with Image.open(io.BytesIO(datos)) as imagen:
            imagen.load()
            if imagen.size != (config.ANCHO, config.ALTO):
                raise ValueError(f"la skin mide {imagen.size[0]}x{imagen.size[1]} y no 64x64")
            rgba = imagen.convert("RGBA")
    except ValueError:
        raise
    except Exception as error:  # PIL levanta de todo: UnidentifiedImageError, OSError...
        raise ValueError(f"no se pudo decodificar el PNG: {error}") from error

    img = np.asarray(rgba, dtype=np.uint8)
    validar_skin(img)
    return img


def cargar_png(ruta: str | Path) -> np.ndarray:
    """Lee un PNG del disco y lo devuelve como `(64, 64, 4)` uint8."""
    return decodificar_png(Path(ruta).read_bytes())


def guardar_png(img: np.ndarray, ruta: str | Path) -> None:
    """Escribe la skin como PNG de 64x64 RGBA, creando la carpeta si falta."""
    img = a_uint8(img)
    validar_skin(img)
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, mode="RGBA").save(ruta, format="PNG", optimize=True)


def a_png_bytes(img: np.ndarray) -> bytes:
    """Serializa la skin a los bytes de un PNG 64x64 (lo que descarga la app)."""
    img = a_uint8(img)
    validar_skin(img)
    buffer = io.BytesIO()
    Image.fromarray(img, mode="RGBA").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Escalas: uint8 (0-255) y float (0-1)
# ---------------------------------------------------------------------------


def a_uint8(img: np.ndarray) -> np.ndarray:
    """Pasa una skin a uint8 0-255. Si ya lo es, la devuelve tal cual."""
    img = np.asarray(img)
    if img.dtype == np.uint8:
        return img
    return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)


def a_float01(img: np.ndarray) -> np.ndarray:
    """Pasa una skin a float32 en 0-1. Si ya es float, solo la acota."""
    img = np.asarray(img)
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    return np.clip(img.astype(np.float32), 0.0, 1.0)


def alfa_01(img: np.ndarray) -> np.ndarray:
    """Canal alfa en float32 0-1, venga la skin en uint8 o en float."""
    return a_float01(img)[..., 3]


# ---------------------------------------------------------------------------
# Canonicalizacion y hash (paso 1)
# ---------------------------------------------------------------------------


def canonicalizar(img: np.ndarray) -> np.ndarray:
    """Pone el RGB en 0 donde el alfa es 0, sin tocar el original.

    Dos razones. Para el modelo: donde no hay pixel, el color es basura que no
    tiene que aprender. Para la deduplicacion: dos skins identicas a la vista
    pueden traer distinta basura abajo del alfa y hashear distinto.
    """
    img = np.array(img, copy=True)
    opaco = a_float01(img)[..., 3] > 0
    img[..., :3] *= opaco[..., None].astype(img.dtype)
    return img


def es_vacia(img: np.ndarray) -> bool:
    """True si la skin es enteramente transparente: no aporta nada y se descarta."""
    return not bool(np.any(alfa_01(img) > 0))


def hash_skin(img: np.ndarray) -> str:
    """SHA-256 de los pixeles ya canonicalizados.

    Es la identidad de la skin: define los duplicados exactos (paso 1) y, por sus
    primeros 8 digitos hexadecimales, el split. Hashea los pixeles y no los bytes
    del archivo, que cambian con el compresor o con los metadatos del PNG.
    """
    canonica = np.ascontiguousarray(canonicalizar(a_uint8(img)))
    return hashlib.sha256(canonica.tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# Condicion (paso 2)
# ---------------------------------------------------------------------------


def detectar_is_slim(img: np.ndarray, umbral: float = config.UMBRAL_ALFA_SLIM) -> bool:
    """True si la skin tiene brazos finos (slim, 3 px de ancho).

    Regla: el bloque `BLOQUE_SLIM` del atlas --x en {54, 55}, y en [20, 31]-- es la
    columna de pixeles que una skin slim no usa. Si TODO ese bloque esta por debajo
    del umbral de alfa, es slim. No hay etiquetas en el dataset: sale de la imagen.

    Es una heuristica y puede fallar en skins raras (una classic que dejo ese
    bloque transparente por descuido). Hay que revisarla a ojo sobre unas 20 skins
    antes de fiarse, y la verificacion se anota en el manifiesto del paso 2.

    La MISMA funcion mide lo generado en el paso 4: por eso el criterio es un
    umbral y no `alfa == 0`, que sobre un alfa continuo no se cumpliria nunca.
    """
    x0, y0, x1, y1 = config.BLOQUE_SLIM
    bloque = alfa_01(img)[y0:y1, x0:x1]
    return bool(np.all(bloque < umbral))


def color_medio(img: np.ndarray) -> np.ndarray:
    """Color medio RGB de la skin, ponderado por alfa, en 0-1.

    Ponderado porque la mitad del atlas suele estar vacia: un promedio plano
    mediria sobre todo cuanta transparencia tiene la skin. Si la skin es vacia
    devuelve negro, que es lo que ya garantiza la canonicalizacion.
    """
    flotante = a_float01(img)
    peso = flotante[..., 3]
    total = float(peso.sum())
    if total <= 0.0:
        return np.zeros(3, dtype=np.float32)
    rgb = (flotante[..., :3] * peso[..., None]).sum(axis=(0, 1)) / total
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def condicion(img: np.ndarray, umbral: float = config.UMBRAL_ALFA_SLIM) -> np.ndarray:
    """La condicion completa de una skin: `[is_slim, mean_r, mean_g, mean_b]`."""
    return np.concatenate(
        [
            np.array([float(detectar_is_slim(img, umbral))], dtype=np.float32),
            color_medio(img),
        ]
    ).astype(np.float32)


def condicion_pedida(is_slim: bool, rgb01) -> np.ndarray:
    """Arma una condicion a mano, para generar: tipo de brazos y color medio 0-1."""
    rgb = np.clip(np.asarray(rgb01, dtype=np.float32).reshape(3), 0.0, 1.0)
    return np.concatenate([np.array([float(bool(is_slim))], dtype=np.float32), rgb])


# ---------------------------------------------------------------------------
# Posprocesamiento de lo generado (pasos 4 y 5, y la app)
# ---------------------------------------------------------------------------


def binarizar_alfa(img: np.ndarray, umbral: float = config.UMBRAL_ALFA_BINARIO) -> np.ndarray:
    """Lleva el alfa a 0 o 255: una skin del juego no tiene semitransparencias."""
    salida = a_uint8(img).copy()
    salida[..., 3] = np.where(alfa_01(img) >= umbral, 255, 0).astype(np.uint8)
    return salida


def forzar_bloque_slim(img: np.ndarray) -> np.ndarray:
    """Pone transparente el bloque de `BLOQUE_SLIM`, para que la skin sea slim de verdad.

    El decoder puede dejar ahi un alfa intermedio y arruinar una skin que se pidio
    slim. Es la unica correccion que se le hace a la salida del modelo, y vale
    porque es exactamente lo que define la condicion.
    """
    salida = a_uint8(img).copy()
    x0, y0, x1, y1 = config.BLOQUE_SLIM
    salida[y0:y1, x0:x1, :] = 0
    return salida


def posprocesar(img: np.ndarray, is_slim: bool = False) -> np.ndarray:
    """Convierte la salida del decoder en un PNG usable como skin.

    Alfa binarizado, RGB en 0 donde el alfa quedo en 0 y, si se pidio slim, el
    bloque de la regla forzado a transparente (AGENTS.md, seccion 7).
    """
    salida = canonicalizar(binarizar_alfa(img))
    if is_slim:
        salida = forzar_bloque_slim(salida)
    return salida


# ---------------------------------------------------------------------------
# Visualizacion (figuras de los pasos 1 y 4, y la app)
# ---------------------------------------------------------------------------


def ampliar(img: np.ndarray, escala: int = 8) -> np.ndarray:
    """Amplia la skin repitiendo pixeles (vecino mas cercano).

    Sin interpolacion: suavizar pixel art lo arruina, y en una figura de 64x64
    ampliada hace ver borrosidad que el modelo no produjo.
    """
    salida = a_uint8(img)
    return np.repeat(np.repeat(salida, escala, axis=0), escala, axis=1)


def componer_sobre(img: np.ndarray, fondo=(255, 255, 255)) -> np.ndarray:
    """Aplana el RGBA sobre un color de fondo y devuelve RGB uint8.

    Para las figuras: matplotlib dibuja el alfa, pero con el fondo explicito se ve
    igual en el PNG, en el notebook y en el PDF impreso.
    """
    flotante = a_float01(img)
    alfa = flotante[..., 3:4]
    base = np.asarray(fondo, dtype=np.float32).reshape(1, 1, 3) / 255.0
    rgb = flotante[..., :3] * alfa + base * (1.0 - alfa)
    return a_uint8(rgb)


def grilla(imagenes, columnas: int = 8, separacion: int = 2) -> np.ndarray:
    """Pega varias skins en un mosaico RGBA, con separacion transparente.

    Devuelve un unico array para guardarlo con `guardar_png`-style o pasarlo a
    `plt.imshow`, en vez de armar una figura con un subplot por skin.
    """
    lista = [a_uint8(i) for i in imagenes]
    if not lista:
        raise ValueError("no hay imagenes para la grilla")
    columnas = max(1, min(columnas, len(lista)))
    filas = -(-len(lista) // columnas)
    alto = filas * config.ALTO + (filas - 1) * separacion
    ancho = columnas * config.ANCHO + (columnas - 1) * separacion
    mosaico = np.zeros((alto, ancho, config.CANALES), dtype=np.uint8)
    for indice, skin in enumerate(lista):
        validar_skin(skin)
        fila, columna = divmod(indice, columnas)
        y = fila * (config.ALTO + separacion)
        x = columna * (config.ANCHO + separacion)
        mosaico[y : y + config.ALTO, x : x + config.ANCHO] = skin
    return mosaico


# ---------------------------------------------------------------------------
# Color: hex <-> 0-1 (lo usa el color_picker de la app)
# ---------------------------------------------------------------------------


def hex_a_rgb01(color: str) -> np.ndarray:
    """"#aabbcc" -> array([r, g, b]) en 0-1."""
    texto = color.strip().lstrip("#")
    if len(texto) != 6:
        raise ValueError(f"color hexadecimal invalido: {color!r}")
    return np.array([int(texto[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def rgb01_a_hex(rgb01) -> str:
    """array([r, g, b]) en 0-1 -> "#aabbcc"."""
    valores = np.clip(np.asarray(rgb01, dtype=np.float32).reshape(3), 0.0, 1.0)
    return "#" + "".join(f"{int(round(v * 255)):02x}" for v in valores)
