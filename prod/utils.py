"""
Modelo y preprocesamiento de la app.

COPIA FIEL de `dev/config.py`, `dev/skin_utils.py` y `dev/model_utils.py`. `prod/`
tiene que poder correr solo, sin `dev/` ni `data/` (AGENTS.md, seccion 7), asi que
el codigo se duplica en vez de importarse. Generado copiando el texto exacto de los
modulos de dev: no se edita a mano de un lado solo.

La que detecta que las dos copias se separaron es la prueba de humo del paso 5:
carga `modelo.pth`, reconstruye y genera con las dos implementaciones y compara.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torch import Tensor
from torchvision.models import ResNet18_Weights, resnet18

RUTA_MODELO = Path(__file__).resolve().parent / "modelo.pth"

# ---------------------------------------------------------------------------
# Constantes (copia de dev/config.py)
# ---------------------------------------------------------------------------

ALTO = 64

ANCHO = 64

CANALES = 4

#: c = [is_slim, mean_r, mean_g, mean_b]
CAMPOS_CONDICION = ("is_slim", "mean_r", "mean_g", "mean_b")

DIM_CONDICION = len(CAMPOS_CONDICION)

#: Bloque del atlas que una skin de brazos finos (slim) no usa: x en {54, 55},
#: y en [20, 31]. Es (x0, y0, x1, y1) con el extremo superior excluido, como un
#: slice de numpy.
BLOQUE_SLIM = (54, 20, 56, 32)

#: Una skin es slim si TODOS los pixeles de BLOQUE_SLIM tienen alfa por debajo de
#: este umbral, en escala 0-1. Con las skins reales el alfa es 0 o 255, asi que
#: equivale a "alfa = 0"; el umbral existe para que las skins generadas --donde el
#: decoder devuelve un alfa continuo-- se midan con la MISMA regla (paso 4 y app).
UMBRAL_ALFA_SLIM = 0.5

#: Mismo umbral para binarizar el alfa al posprocesar lo generado.
UMBRAL_ALFA_BINARIO = 0.5

DIM_LATENTE = 128

#: Con entradas de 64x64 el stem de ResNet reduce demasiado rapido y el pixel art
#: pierde detalle. Sin maxpool el mapa final es de 4x4x512 (AGENTS.md, seccion 3).
QUITAR_MAXPOOL = True

#: Salida del pooling global de ResNet18.
DIM_FEATURES = 512

#: Lado del mapa de features que entra al decoder.
LADO_FEATURES = 4

#: Canales de los cuatro bloques de convolucion transpuesta: 4->8->16->32->64 px.
CANALES_DECODER = (512, 256, 128, 64, 32)

#: Acota logvar por estabilidad numerica.
LOGVAR_MIN = -10.0

LOGVAR_MAX = 10.0

#: Normalizacion de ImageNet, aplicada SOLO al RGB dentro del modelo. El alfa
#: queda en 0-1: no viene de ImageNet y no tiene estadisticas que replicar.
MEDIA_IMAGENET = (0.485, 0.456, 0.406)

DESVIO_IMAGENET = (0.229, 0.224, 0.225)

N_PASOS_INTERPOLACION = 8


# ---------------------------------------------------------------------------
# Skins: decodificar, condicion y posprocesamiento (copia de dev/skin_utils.py)
# ---------------------------------------------------------------------------

def validar_skin(img: np.ndarray) -> None:
    """Aborta si `img` no es una skin de 64x64 RGBA."""
    esperada = (ALTO, ANCHO, CANALES)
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
            if imagen.size != (ANCHO, ALTO):
                raise ValueError(f"la skin mide {imagen.size[0]}x{imagen.size[1]} y no 64x64")
            rgba = imagen.convert("RGBA")
    except ValueError:
        raise
    except Exception as error:  # PIL levanta de todo: UnidentifiedImageError, OSError...
        raise ValueError(f"no se pudo decodificar el PNG: {error}") from error

    img = np.asarray(rgba, dtype=np.uint8)
    validar_skin(img)
    return img

def a_png_bytes(img: np.ndarray) -> bytes:
    """Serializa la skin a los bytes de un PNG 64x64 (lo que descarga la app)."""
    img = a_uint8(img)
    validar_skin(img)
    buffer = io.BytesIO()
    Image.fromarray(img, mode="RGBA").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()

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

def detectar_is_slim(img: np.ndarray, umbral: float = UMBRAL_ALFA_SLIM) -> bool:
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
    x0, y0, x1, y1 = BLOQUE_SLIM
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

def condicion(img: np.ndarray, umbral: float = UMBRAL_ALFA_SLIM) -> np.ndarray:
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

def binarizar_alfa(img: np.ndarray, umbral: float = UMBRAL_ALFA_BINARIO) -> np.ndarray:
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
    x0, y0, x1, y1 = BLOQUE_SLIM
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
    alto = filas * ALTO + (filas - 1) * separacion
    ancho = columnas * ANCHO + (columnas - 1) * separacion
    mosaico = np.zeros((alto, ancho, CANALES), dtype=np.uint8)
    for indice, skin in enumerate(lista):
        validar_skin(skin)
        fila, columna = divmod(indice, columnas)
        y = fila * (ALTO + separacion)
        x = columna * (ANCHO + separacion)
        mosaico[y : y + ALTO, x : x + ANCHO] = skin
    return mosaico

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


# ---------------------------------------------------------------------------
# El CVAE y la generacion (copia de dev/model_utils.py)
# ---------------------------------------------------------------------------

def construir_resnet(
    preentrenado: bool = True, quitar_maxpool: bool = QUITAR_MAXPOOL
) -> nn.Module:
    """ResNet18 lista para usar como encoder: 4 canales de entrada y sin `fc`.

    Tres cambios sobre la red de torchvision:

    1. `conv1` pasa de 3 a 4 canales. Las skins son RGBA y la transparencia es
       informacion (que partes del atlas se usan). Los filtros preentrenados de
       RGB se copian tal cual y el canal alfa arranca con el promedio de esos
       filtros, que es el equivalente a tratarlo como un canal de luminancia: no
       rompe las features aprendidas y deja que el ajuste las especialice.
    2. Se quita el `maxpool`. Con entradas de 64x64 el stem reduce demasiado rapido
       y el pixel art pierde detalle; sin el, el mapa final es de 4x4x512.
    3. `fc` se reemplaza por `Identity`: la salida del encoder es el vector de 512
       del pooling global, no una clasificacion de ImageNet.

    Con `preentrenado=False` es exactamente la misma arquitectura con pesos al azar:
    es el experimento E0 (`scratch`), el baseline que muestra que aporta ImageNet.
    """
    pesos = ResNet18_Weights.IMAGENET1K_V1 if preentrenado else None
    red = resnet18(weights=pesos)

    conv1_rgb = red.conv1
    conv1 = nn.Conv2d(
        CANALES,
        conv1_rgb.out_channels,
        kernel_size=conv1_rgb.kernel_size,
        stride=conv1_rgb.stride,
        padding=conv1_rgb.padding,
        bias=conv1_rgb.bias is not None,
    )
    if preentrenado:
        with torch.no_grad():
            conv1.weight[:, :3] = conv1_rgb.weight
            conv1.weight[:, 3:] = conv1_rgb.weight.mean(dim=1, keepdim=True)
    red.conv1 = conv1

    if quitar_maxpool:
        red.maxpool = nn.Identity()
    red.fc = nn.Identity()
    return red

class Encoder(nn.Module):
    """ResNet18 + las dos cabezas lineales que dan `mu` y `logvar`.

    La normalizacion vive adentro del modulo, como buffers: asi viaja dentro del
    `state_dict` y la app no puede equivocarse al preprocesar. Se normaliza SOLO el
    RGB con la media y el desvio de ImageNet; el alfa queda en 0-1, porque no viene
    de ImageNet y no tiene estadisticas que replicar (media 0 y desvio 1).
    """

    def __init__(
        self,
        dim_latente: int = DIM_LATENTE,
        dim_condicion: int = DIM_CONDICION,
        preentrenado: bool = True,
        quitar_maxpool: bool = QUITAR_MAXPOOL,
    ) -> None:
        super().__init__()
        self.resnet = construir_resnet(preentrenado, quitar_maxpool)
        self.a_mu = nn.Linear(DIM_FEATURES + dim_condicion, dim_latente)
        self.a_logvar = nn.Linear(DIM_FEATURES + dim_condicion, dim_latente)

        media = torch.tensor([*MEDIA_IMAGENET, 0.0]).view(1, CANALES, 1, 1)
        desvio = torch.tensor([*DESVIO_IMAGENET, 1.0]).view(1, CANALES, 1, 1)
        self.register_buffer("media", media)
        self.register_buffer("desvio", desvio)

    def normalizar(self, x: torch.Tensor) -> torch.Tensor:
        """Lleva una skin en 0-1 a la escala que espera la ResNet preentrenada."""
        return (x - self.media) / self.desvio

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rasgos = self.resnet(self.normalizar(x))
        juntos = torch.cat([rasgos, c], dim=1)
        mu = self.a_mu(juntos)
        logvar = self.a_logvar(juntos).clamp(LOGVAR_MIN, LOGVAR_MAX)
        return mu, logvar

class Decoder(nn.Module):
    """`[z, c]` -> skin de 64x64 RGBA en 0-1.

    Una capa lineal expande el latente a un mapa de 4x4x512 --el mismo tamano que
    deja el encoder-- y cuatro bloques de convolucion transpuesta lo duplican hasta
    64x64. La ultima es una convolucion comun de 3x3: la transpuesta deja patrones
    de tablero, y con pixel art eso se ve, asi que el ultimo paso suaviza los
    artefactos sin cambiar la resolucion. El `sigmoid` final deja la salida en 0-1,
    la misma escala que la entrada del encoder.
    """

    def __init__(
        self,
        dim_latente: int = DIM_LATENTE,
        dim_condicion: int = DIM_CONDICION,
        canales: tuple[int, ...] = CANALES_DECODER,
        lado: int = LADO_FEATURES,
    ) -> None:
        super().__init__()
        self.canales = tuple(canales)
        self.lado = lado

        self.proyeccion = nn.Sequential(
            nn.Linear(dim_latente + dim_condicion, self.canales[0] * lado * lado),
            nn.ReLU(inplace=True),
        )
        bloques: list[nn.Module] = []
        for entrada, salida in zip(self.canales[:-1], self.canales[1:]):
            bloques += [
                nn.ConvTranspose2d(entrada, salida, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(salida),
                nn.ReLU(inplace=True),
            ]
        self.bloques = nn.Sequential(*bloques)
        self.salida = nn.Conv2d(self.canales[-1], CANALES, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.proyeccion(torch.cat([z, c], dim=1))
        h = h.view(-1, self.canales[0], self.lado, self.lado)
        return torch.sigmoid(self.salida(self.bloques(h)))

class CVAE(nn.Module):
    """Autoencoder variacional condicional de skins."""

    def __init__(
        self,
        dim_latente: int = DIM_LATENTE,
        dim_condicion: int = DIM_CONDICION,
        preentrenado: bool = True,
        quitar_maxpool: bool = QUITAR_MAXPOOL,
        canales_decoder: tuple[int, ...] = CANALES_DECODER,
    ) -> None:
        super().__init__()
        self.dim_latente = dim_latente
        self.dim_condicion = dim_condicion
        self.quitar_maxpool = quitar_maxpool
        self.encoder_congelado = False
        self.encoder = Encoder(dim_latente, dim_condicion, preentrenado, quitar_maxpool)
        self.decoder = Decoder(dim_latente, dim_condicion, canales_decoder)

    # -- fases del entrenamiento ------------------------------------------
    def congelar_encoder(self, congelar: bool = True) -> None:
        """Congela o descongela la ResNet (no las cabezas `mu`/`logvar`).

        Fase 1: congelada, se entrenan las cabezas y el decoder. Fase 2 (solo el
        experimento `finetune`): descongelada con un lr mas bajo. Las cabezas se
        entrenan siempre: son nuevas y con pesos al azar, y dejarlas quietas no
        tendria sentido.
        """
        self.encoder_congelado = congelar
        for parametro in self.encoder.resnet.parameters():
            parametro.requires_grad = not congelar
        self.train(self.training)

    def train(self, modo: bool = True):
        """Igual que `nn.Module.train`, pero deja la ResNet en `eval` si esta congelada.

        Si no, sus capas BatchNorm seguirian actualizando `running_mean` y
        `running_var` con las skins, y el encoder "congelado" cambiaria de
        comportamiento epoch a epoch: la fase 1 dejaria de ser comparable.
        """
        super().train(modo)
        if modo and self.encoder_congelado:
            self.encoder.resnet.eval()
        return self

    # -- paso hacia adelante ----------------------------------------------
    def forward(self, x: torch.Tensor, c: torch.Tensor) -> dict[str, torch.Tensor]:
        mu, logvar = self.encoder(x, c)
        z = reparametrizar(mu, logvar) if self.training else mu
        return {"rec": self.decoder(z, c), "mu": mu, "logvar": logvar, "z": z}

def reparametrizar(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """`z = mu + exp(0.5 logvar) * eps`, con `eps ~ N(0, I)`.

    El truco de reparametrizacion: el muestreo queda fuera del camino del
    gradiente, asi que la red se puede entrenar por retropropagacion.
    """
    return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

def imagen_a_tensor(img: np.ndarray) -> torch.Tensor:
    """Skin `(64, 64, 4)` uint8 o float -> tensor `(4, 64, 64)` float32 en 0-1."""
    arreglo = np.asarray(img)
    if arreglo.dtype == np.uint8:
        arreglo = arreglo.astype(np.float32) / 255.0
    else:
        arreglo = np.clip(arreglo.astype(np.float32), 0.0, 1.0)
    return torch.from_numpy(np.ascontiguousarray(arreglo.transpose(2, 0, 1)))

def lote_a_tensor(imagenes) -> torch.Tensor:
    """Varias skins -> tensor `(N, 4, 64, 64)` float32 en 0-1."""
    return torch.stack([imagen_a_tensor(i) for i in imagenes])

def tensor_a_imagenes(tensor: torch.Tensor) -> list[np.ndarray]:
    """Tensor `(N, 4, 64, 64)` o `(4, 64, 64)` en 0-1 -> lista de skins uint8 HWC."""
    datos = tensor.detach().float().clamp(0.0, 1.0).cpu()
    if datos.dim() == 3:
        datos = datos.unsqueeze(0)
    arreglo = (datos.permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
    return [arreglo[i] for i in range(arreglo.shape[0])]

def tensor_a_imagen(tensor: torch.Tensor) -> np.ndarray:
    """Igual que `tensor_a_imagenes`, para una sola skin."""
    return tensor_a_imagenes(tensor)[0]

def condiciones_a_tensor(condiciones) -> torch.Tensor:
    """Condiciones (array, lista de arrays o tensor) -> tensor `(N, 4)` float32."""
    if isinstance(condiciones, torch.Tensor):
        tensor = condiciones.detach().float()
    else:
        tensor = torch.as_tensor(np.asarray(condiciones, dtype=np.float32))
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.shape[1] != DIM_CONDICION:
        raise ValueError(f"la condicion tiene que ser de {DIM_CONDICION} valores")
    return tensor

def muestrear_z(
    cantidad: int,
    dim_latente: int = DIM_LATENTE,
    semilla: int | None = None,
    dispositivo: torch.device | str = "cpu",
) -> torch.Tensor:
    """`z ~ N(0, I)` de forma `(cantidad, dim_latente)`.

    Con `semilla` usa un generador propio en vez de tocar el estado global de
    torch: asi la app puede repetir una skin por su semilla sin alterar el resto.
    """
    if semilla is None:
        return torch.randn(cantidad, dim_latente, device=dispositivo)
    generador = torch.Generator(device="cpu").manual_seed(int(semilla))
    return torch.randn(cantidad, dim_latente, generator=generador).to(dispositivo)

@torch.no_grad()
def generar(
    modelo: CVAE,
    condiciones,
    z: torch.Tensor | None = None,
    semilla: int | None = None,
) -> torch.Tensor:
    """Genera skins con la condicion pedida: `(N, 4, 64, 64)` float en 0-1.

    Devuelve la salida cruda del decoder. El posprocesamiento (alfa binarizado,
    bloque slim) es de `skin_utils.posprocesar`, para que el paso 4 pueda medir las
    dos cosas: lo que produce el modelo y lo que ve el usuario.
    """
    modelo.eval()
    c = condiciones_a_tensor(condiciones).to(_dispositivo_de(modelo))
    if z is None:
        z = muestrear_z(c.shape[0], modelo.dim_latente, semilla, _dispositivo_de(modelo))
    z = z.to(_dispositivo_de(modelo))
    if z.shape[0] != c.shape[0]:
        raise ValueError(f"z trae {z.shape[0]} filas y la condicion {c.shape[0]}")
    return modelo.decoder(z, c)

@torch.no_grad()
def reconstruir(
    modelo: CVAE, x: torch.Tensor, condiciones=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruye skins y devuelve `(reconstruccion, mu)`.

    Usa `mu` y no una muestra de la posterior: una reconstruccion tiene que ser
    reproducible. Si se pasa `condiciones`, decodifica con esa condicion en vez de
    la de la skin --es lo que hace la app para pasar una skin a slim o recolorearla
    manteniendo su latente--.
    """
    modelo.eval()
    dispositivo = _dispositivo_de(modelo)
    x = x.to(dispositivo).float()
    if x.dim() == 3:
        x = x.unsqueeze(0)

    c_origen = _condicion_de_las_imagenes(x).to(dispositivo)
    mu, _ = modelo.encoder(x, c_origen)
    c_destino = c_origen if condiciones is None else condiciones_a_tensor(condiciones).to(dispositivo)
    return modelo.decoder(mu, c_destino), mu

@torch.no_grad()
def interpolar(
    modelo: CVAE,
    z0: torch.Tensor,
    c0: torch.Tensor,
    z1: torch.Tensor,
    c1: torch.Tensor,
    pasos: int = N_PASOS_INTERPOLACION,
) -> torch.Tensor:
    """Interpola linealmente latente Y condicion, y devuelve `(pasos, 4, 64, 64)`.

    Las dos cosas a la vez: si se interpolara solo `z`, el color medio y el tipo de
    brazos saltarian de golpe en el medio de la secuencia.
    """
    if pasos < 2:
        raise ValueError("hacen falta al menos 2 pasos")
    modelo.eval()
    dispositivo = _dispositivo_de(modelo)
    z0, z1 = z0.reshape(1, -1).to(dispositivo), z1.reshape(1, -1).to(dispositivo)
    c0 = condiciones_a_tensor(c0).to(dispositivo)
    c1 = condiciones_a_tensor(c1).to(dispositivo)

    pesos = torch.linspace(0.0, 1.0, pasos, device=dispositivo).view(-1, 1)
    z = z0 * (1.0 - pesos) + z1 * pesos
    c = c0 * (1.0 - pesos) + c1 * pesos
    return modelo.decoder(z, c)

def _dispositivo_de(modelo: nn.Module) -> torch.device:
    return next(modelo.parameters()).device

def _condicion_de_las_imagenes(x: torch.Tensor) -> torch.Tensor:
    """Calcula la condicion de un lote de tensores, con la regla de `skin_utils`.

    Importa `skin_utils` adentro para no crear un import circular en la copia de
    `prod/utils.py`, donde las dos mitades viven en el mismo archivo.
    """

    imagenes = tensor_a_imagenes(x)
    return torch.stack([torch.from_numpy(condicion(i)) for i in imagenes])

#: Version del formato de `modelo.pth`. Si cambia la estructura del diccionario,
#: subirla, para que la app pueda rechazar un archivo viejo con un mensaje claro.
FORMATO_MODELO = 1

def cargar_modelo(
    ruta: Path | str = RUTA_MODELO,
    dispositivo: torch.device | str = "cpu",
) -> tuple[CVAE, dict]:
    """Carga `modelo.pth` y devuelve `(modelo en eval, metadatos)`.

    Construye la red con `preentrenado=False` y le pone los pesos del archivo: la
    app no descarga nada de internet al arrancar (AGENTS.md, seccion 7).
    """
    datos = torch.load(Path(ruta), map_location=dispositivo, weights_only=True)
    if datos.get("formato") != FORMATO_MODELO:
        raise ValueError(
            f"modelo.pth es del formato {datos.get('formato')!r} y este codigo espera "
            f"{FORMATO_MODELO}: hay que volver a correr el paso 5"
        )
    modelo = CVAE(
        dim_latente=int(datos["dim_latente"]),
        dim_condicion=int(datos["dim_condicion"]),
        preentrenado=False,
        quitar_maxpool=bool(datos["quitar_maxpool"]),
        canales_decoder=tuple(datos["canales_decoder"]),
    )
    modelo.load_state_dict(datos["state_dict"])
    modelo.to(dispositivo).eval()
    return modelo, {k: v for k, v in datos.items() if k != "state_dict"}
