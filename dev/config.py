"""
Configuracion compartida por los cinco pasos del pipeline.

Unica fuente de verdad de las rutas, los parametros del dataset, de la condicion,
del modelo, del entrenamiento y de la evaluacion (AGENTS.md, seccion 8). Ningun
paso define un parametro por su cuenta: lo lee de aca, y si hace falta cambiarlo
sin editar el archivo se pasa por variable de entorno con los helpers `env_*`.

Lo que se cambie aca hay que replicarlo en `prod/utils.py` --que no puede importar
de `dev/`--, volver a correr los pasos que dependan de el y regenerar su
documentacion.

No se importa `torch` al nivel del modulo a proposito: el paso 1 solo necesita
rutas y semillas, y pagar el import de torch (varios segundos) para eso no tiene
sentido. Las funciones que lo precisan lo importan adentro.
"""

from __future__ import annotations

import os
import random
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
# Absolutas y derivadas de la ubicacion de este archivo: los scripts se corren
# desde dev/, pero los notebooks pueden arrancar desde notebooks/ o desde la copia
# que clona Colab, y una ruta relativa se rompe en alguno de los tres casos.

DIR_DEV = Path(__file__).resolve().parent
RAIZ = DIR_DEV.parent

#: Raiz de todo lo que genera el pipeline. Se puede mover con la variable de
#: entorno DIR_DATA, y hace falta en Kaggle: ahi /kaggle/working se guarda entero
#: como output del notebook y tiene un tope de archivos, asi que las 30.000 skins
#: del paso 1 no pueden vivir adentro. Se apunta a /kaggle/temp, que no se guarda.
DIR_DATA = Path(os.environ.get("DIR_DATA") or (RAIZ / "data"))
DIR_RAW = DIR_DATA / "raw"
DIR_SKINS = DIR_DATA / "skins"
DIR_PROCESSED = DIR_DATA / "processed"
DIR_CHECKPOINTS = DIR_DATA / "checkpoints"
DIR_RESULTS = DIR_DATA / "results"

DIR_PROD = RAIZ / "prod"
RUTA_MODELO_EXPORTADO = DIR_PROD / "modelo.pth"

# ---------------------------------------------------------------------------
# Dataset (paso 1)
# ---------------------------------------------------------------------------

#: Repositorio de Hugging Face. Se lee sin iniciar sesion (verificado el 3-dic-2026).
REPO_DATASET = "javi22/minecraft-skins"
TIPO_REPO = "dataset"

#: Commit al que se fija la descarga, para que el paso 1 sea reproducible.
REVISION = "19cea14de97db2af4a72241d08c70823340dd525"

#: Los 80 shards se llaman data/skins-00000.parquet ... data/skins-00079.parquet.
PATRON_SHARD = "data/skins-{:05d}.parquet"
SHARD = 0

#: Solo el formato moderno: las de 64x32 son skins viejas.
TIPO_SKIN = "64x64"
ALTO = 64
ANCHO = 64
CANALES = 4

#: Cantidad de skins unicas que se muestrean del shard.
N_SKINS = 30_000

#: Filas que lee de una por vez `pyarrow` al recorrer el parquet.
TAM_LOTE_PARQUET = 2_000

#: Split por hash: int(sha256[:8], 16) % 100 -> < 80 train, < 90 val, resto test.
CORTE_TRAIN = 80
CORTE_VAL = 90
SPLITS = ("train", "val", "test")

# ---------------------------------------------------------------------------
# Condicion (paso 2)
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# Modelo (paso 3, model_utils.py)
# ---------------------------------------------------------------------------

DIM_LATENTE = 128

#: Pesos del encoder. El paso 3 los descarga de download.pytorch.org; la app los
#: carga desde modelo.pth y construye el encoder con weights=None.
PESOS_RESNET = "IMAGENET1K_V1"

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

# ---------------------------------------------------------------------------
# Entrenamiento (paso 3)
# ---------------------------------------------------------------------------

#: scratch (E0) | frozen (E1) | finetune (E2). Ver AGENTS.md, seccion 4.
EXPERIMENTO = "finetune"
EXPERIMENTOS = ("scratch", "frozen", "finetune")

TAM_BATCH = 128

#: Fase 1: encoder congelado, se entrenan las cabezas (mu, logvar) y el decoder.
EPOCHS_FASE1 = 20
LR_FASE1 = 1e-3

#: Fase 2 (solo finetune): se descongela todo con un lr mas bajo.
EPOCHS_FASE2 = 15
LR_FASE2 = 1e-4

#: E0 entrena completo con un solo learning rate.
EPOCHS_SCRATCH = EPOCHS_FASE1 + EPOCHS_FASE2
LR_SCRATCH = 1e-3

#: Peso del termino KL, con calentamiento lineal desde 0 durante los primeros
#: epochs para evitar el colapso del posterior.
BETA = 1.0
EPOCHS_CALENTAMIENTO = 5

#: Los tensores ya estan enteros en RAM, asi que no hay nada que paralelizar: los
#: subprocesos solo agregarian overhead (y en Windows rompen los notebooks).
NUM_WORKERS = 0

#: Precision mixta cuando hay CUDA, calculando la perdida en float32.
USAR_AMP = True

#: SMOKE=1: un epoch sobre un subconjunto chico, en CPU y sin escribir checkpoint.
#: Es la unica forma de verificar el paso 3 sin GPU (AGENTS.md, seccion 5).
SMOKE = False

#: EXPORTAR_ZIP=1: al terminar, el paso 3 empaqueta la carpeta de ESA corrida en
#: `paso3_<corrida>_<fecha>.zip` y lo verifica, para bajarlo de Kaggle o Colab.
EXPORTAR_ZIP = True
SMOKE_N = 256
SMOKE_EPOCHS = 1
SMOKE_BATCH = 32

# ---------------------------------------------------------------------------
# Evaluacion (paso 4)
# ---------------------------------------------------------------------------

#: Skins generadas para medir la fidelidad a la condicion: mitad classic, mitad slim.
N_MUESTRAS_EVAL = 2_000

#: Una dimension del latente cuenta como activa si la varianza de su mu entre las
#: skins supera este umbral. Sirve para detectar el colapso del posterior.
UMBRAL_UNIDAD_ACTIVA = 0.01

#: Filas de las grillas de figuras del paso 4.
N_RECONSTRUCCIONES = 8
N_PASOS_INTERPOLACION = 8

# ---------------------------------------------------------------------------
# Reproducibilidad
# ---------------------------------------------------------------------------

SEMILLA = 42


def fijar_semillas(semilla: int = SEMILLA, deterministico: bool = False) -> None:
    """Fija las semillas de `random`, `numpy`, `torch` y `torch.cuda`.

    Con `deterministico=True` --el paso 3-- pide ademas kernels deterministas a
    cuDNN. Aun asi, en GPU puede quedar una variacion minima entre corridas: es
    una limitacion a declarar, no a esconder.
    """
    random.seed(semilla)
    os.environ["PYTHONHASHSEED"] = str(semilla)

    try:
        import numpy as np

        np.random.seed(semilla)
    except ImportError:
        pass

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    if deterministico:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def dispositivo():
    """`cuda` si esta disponible, `cpu` si no."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Parametros por variable de entorno
# ---------------------------------------------------------------------------
# No se usa argparse: un notebook ejecutado no recibe argumentos de linea de
# comandos (AGENTS.md, seccion 5). En local se pasa `BETA=0.5 python 03_train.py`
# y en Colab se edita la celda de parametros.


def env_str(nombre: str, defecto: str) -> str:
    """Lee la variable de entorno `nombre`, o devuelve `defecto`."""
    valor = os.environ.get(nombre)
    return defecto if valor is None or valor == "" else valor


def env_int(nombre: str, defecto: int) -> int:
    """Igual que `env_str`, convirtiendo a entero."""
    return int(env_str(nombre, str(defecto)))


def env_float(nombre: str, defecto: float) -> float:
    """Igual que `env_str`, convirtiendo a float."""
    return float(env_str(nombre, str(defecto)))


def env_bool(nombre: str, defecto: bool) -> bool:
    """Igual que `env_str`, interpretando 1/true/si/yes como verdadero."""
    valor = env_str(nombre, "1" if defecto else "0").strip().lower()
    if valor in {"1", "true", "t", "si", "s", "yes", "y"}:
        return True
    if valor in {"0", "false", "f", "no", "n"}:
        return False
    raise ValueError(f"{nombre}={valor!r} no es un booleano")


# ---------------------------------------------------------------------------
# Entorno
# ---------------------------------------------------------------------------


def en_colab() -> bool:
    """True si el codigo corre dentro de Google Colab."""
    import sys

    return "google.colab" in sys.modules


def versiones() -> dict[str, str]:
    """Versiones de las librerias que determinan el resultado del pipeline.

    Lo que no este instalado figura como `"no instalado"`: el paso 1 corre sin
    torch y el manifiesto tiene que poder escribirse igual.
    """
    import sys
    from importlib import metadata

    datos = {"python": sys.version.split()[0]}
    # torch y torchvision se importan: solo el modulo trae el sufijo de la rueda
    # (+cpu, +cu130), que los metadatos pierden y que dice donde corrio el paso.
    # str() porque torch.__version__ es un TorchVersion, no un str: si este dict
    # termina dentro de un .pt, el archivo deja de cargar con weights_only=True
    # (ver el paso 3).
    for modulo in ("torch", "torchvision"):
        try:
            datos[modulo] = str(__import__(modulo).__version__)
        except ImportError:
            datos[modulo] = "no instalado"
    # El resto se lee de los metadatos del paquete, SIN importarlo. Importar
    # sklearn solo para leer su version mete en el proceso el OpenMP de MSVC
    # (vcomp140) y el BLAS de scipy junto al OpenMP de Intel que ya cargo torch,
    # y en Windows eso colgaba de forma intermitente el kernel de Jupyter en esta
    # misma celda (paso 5, 13-dic-2026), aunque el paso no use sklearn.
    for distribucion in ("numpy", "pillow", "scikit-learn", "pyarrow", "huggingface_hub"):
        try:
            datos[distribucion] = metadata.version(distribucion)
        except metadata.PackageNotFoundError:
            datos[distribucion] = "no instalado"
    return datos


def info_entorno(semilla: int = SEMILLA) -> dict:
    """Diccionario con la identidad de la corrida: va en todos los manifiestos."""
    info = {
        "fecha": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dispositivo": "cpu",
        "gpu": None,
        "colab": en_colab(),
        "semilla": semilla,
        "dataset": REPO_DATASET,
        "revision": REVISION,
        "versiones": versiones(),
    }
    try:
        import torch

        if torch.cuda.is_available():
            info["dispositivo"] = "cuda"
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def imprimir_entorno(semilla: int = SEMILLA) -> dict:
    """Imprime la ficha de la corrida y la devuelve.

    Es la celda 2 de todos los notebooks y la primera pagina del PDF de evidencia:
    es lo que identifica a que corrida corresponde cada documento (AGENTS.md,
    secciones 5 y 6).
    """
    info = info_entorno(semilla)
    ancho = 72
    print("=" * ancho)
    print("  Generador de skins de Minecraft con un CVAE - entorno de la corrida")
    print("=" * ancho)
    print(f"  Fecha y hora    : {info['fecha']}")
    print(f"  Dispositivo     : {info['dispositivo']}" + (f" ({info['gpu']})" if info["gpu"] else ""))
    print(f"  Colab           : {'si' if info['colab'] else 'no'}")
    print(f"  Semilla         : {info['semilla']}")
    print(f"  Dataset         : {info['dataset']}")
    print(f"  Revision        : {info['revision']}")
    print(f"  Raiz del repo   : {RAIZ}")
    print("-" * ancho)
    for clave, valor in info["versiones"].items():
        print(f"  {clave:<15} : {valor}")
    print("=" * ancho)
    return info


# ---------------------------------------------------------------------------
# Utilidades de los pasos
# ---------------------------------------------------------------------------


def exigir_destino_libre(ruta: Path) -> None:
    """Aborta si `ruta` ya existe.

    Los scripts nunca pisan un destino (AGENTS.md, seccion 4): para rehacerlo hay
    que borrarlo a mano, asi no se pierde una corrida buena por descuido.
    """
    if Path(ruta).exists():
        raise SystemExit(
            f"ERROR: {ruta} ya existe. Los pasos no pisan destinos: borrala para rehacerla.\n"
            f"       (rm -rf '{ruta}')"
        )


def split_de_hash(sha256: str) -> str:
    """Devuelve el split ('train', 'val' o 'test') que le toca a un hash.

    Deterministico y sin semilla: no depende del orden de las filas del parquet ni
    de cuantas skins se muestreen, asi que la misma skin cae siempre en la misma
    particion (AGENTS.md, seccion 3).
    """
    resto = int(sha256[:8], 16) % 100
    if resto < CORTE_TRAIN:
        return "train"
    if resto < CORTE_VAL:
        return "val"
    return "test"


def ruta_shard(numero: int = SHARD) -> str:
    """Nombre del parquet numero `numero` dentro del repo de Hugging Face."""
    return PATRON_SHARD.format(numero)


def dir_corrida(experimento: str, etiqueta: str | None = None) -> Path:
    """Carpeta de checkpoints de una corrida: `data/checkpoints/<experimento>[_<etiqueta>]`."""
    nombre = experimento if not etiqueta else f"{experimento}_{etiqueta}"
    return DIR_CHECKPOINTS / nombre
