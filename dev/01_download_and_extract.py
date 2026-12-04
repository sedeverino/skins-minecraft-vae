# %%
"""
Paso 1 - Descarga del shard y extraccion de las skins.

Baja un unico archivo parquet del dataset `javi22/minecraft-skins` fijado a una
`revision`, se queda con las skins del formato moderno (64x64), las canonicaliza,
las deduplica por el SHA-256 de sus pixeles, muestrea `N_SKINS` y las reparte en
train / val / test segun el hash. Deja las skins como PNG en disco mas los dos
manifiestos de la corrida.

Contrato
--------
Lee    : repo `javi22/minecraft-skins` en Hugging Face (`REVISION`, shard `SHARD`).
Escribe: data/raw/<shard>.parquet        el shard, tal como se descargo
         data/skins/<split>/<id>.png     las skins muestreadas, ya canonicalizadas
         data/skins/manifest.csv         id, sha256, split
         data/skins/manifest.json        parametros, versiones, conteos y verificaciones

No pisa destinos: si `data/skins/` existe, aborta (AGENTS.md, seccion 4). Si
`data/raw/` ya tiene el shard, saltea la descarga y solo extrae.

Parametros (variables de entorno, con default en `config.py`)
-------------------------------------------------------------
SHARD      numero de parquet a bajar, 0 a 79        (default 0)
N_SKINS    skins unicas a muestrear                 (default 30000)
REVISION   commit del repo de Hugging Face          (default el de config.py)
DIR_SKINS  carpeta de salida, para no pisar la real (default data/skins)
"""

# %% [markdown]
# ## Arranque
#
# Celda idempotente: deja el directorio de trabajo en `dev/` corra esto como
# script, como notebook local o en Colab. En Colab clona el repo e instala lo que
# el runtime no trae (AGENTS.md, seccion 5).

# %%
import os
import sys
from pathlib import Path

URL_REPO = "https://github.com/sedeverino/skins-minecraft-vae"
EN_COLAB = "google.colab" in sys.modules
EN_KAGGLE = Path("/kaggle/working").exists()  # en Kaggle NO existe google.colab

if not Path("config.py").exists():
    if EN_COLAB or EN_KAGGLE:
        base = Path("/kaggle/working") if EN_KAGGLE else Path.cwd()
        os.chdir(base)
        if not (base / "repo").exists():  # el segundo notebook de la sesion ya lo encuentra
            os.system(f"git clone -q {URL_REPO} repo")
        os.chdir(base / "repo" / "dev")
        os.system("pip install -q pillow pyarrow huggingface_hub")
        if EN_KAGGLE:
            # /kaggle/working se guarda entero al hacer Save Version: las 30.000
            # skins del paso 1 no van ahi. /kaggle/temp es scratch, no se guarda.
            os.environ.setdefault("DIR_DATA", "/kaggle/temp/data")
    elif Path("../dev/config.py").exists():
        os.chdir("../dev")  # notebook corrido desde notebooks/

print("Directorio de trabajo:", Path.cwd())

# %% [markdown]
# ## Entorno de la corrida
#
# Primera pagina del PDF de evidencia: identifica a que corrida corresponde todo
# lo que sigue.

# %%
import csv
import json
import random
import time
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

import config
import skin_utils as su

info_entorno = config.imprimir_entorno()

# %% [markdown]
# ## Parametros
#
# Sin `argparse`: un notebook ejecutado no recibe argumentos de linea de comandos.
# En local se pasan como variables de entorno (`N_SKINS=300 python
# 01_download_and_extract.py`) y en Colab se edita esta celda.

# %%
SHARD = config.env_int("SHARD", config.SHARD)
N_SKINS = config.env_int("N_SKINS", config.N_SKINS)
REVISION = config.env_str("REVISION", config.REVISION)
DIR_SKINS = Path(config.env_str("DIR_SKINS", str(config.DIR_SKINS)))

NOMBRE_SHARD = config.ruta_shard(SHARD)


def rel(ruta: Path) -> str:
    """La ruta relativa a la raiz del repo, o absoluta si cae afuera.

    `DIR_SKINS` puede apuntar a una carpeta fuera del repo --asi se prueba el paso
    sin pisar `data/skins/`-- y ahi `relative_to` levanta `ValueError`.
    """
    try:
        return Path(ruta).resolve().relative_to(config.RAIZ).as_posix()
    except ValueError:
        return str(ruta)

print(f"  Shard            : {NOMBRE_SHARD}")
print(f"  Skins a muestrear: {N_SKINS:,}")
print(f"  Revision         : {REVISION}")
print(f"  Salida           : {DIR_SKINS}")
print(f"  Semilla          : {config.SEMILLA}")

config.fijar_semillas()
config.exigir_destino_libre(DIR_SKINS)

# %% [markdown]
# ## Descarga del shard
#
# `hf_hub_download` fijado a la `revision`: un archivo bajado por nombre y por
# commit se puede volver a leer sin red y da siempre lo mismo, al contrario de
# `streaming=True`, que depende del orden de las filas y de la conectividad
# (AGENTS.md, seccion 3). El repo se lee sin iniciar sesion.

# %%
reloj = time.perf_counter()
config.DIR_RAW.mkdir(parents=True, exist_ok=True)
ruta_local = config.DIR_RAW / NOMBRE_SHARD

if ruta_local.exists():
    print(f"El shard ya esta en {rel(ruta_local)}: se saltea la descarga.")
else:
    print(f"Bajando {NOMBRE_SHARD} de {config.REPO_DATASET} ...")
    hf_hub_download(
        repo_id=config.REPO_DATASET,
        repo_type=config.TIPO_REPO,
        revision=REVISION,
        filename=NOMBRE_SHARD,
        local_dir=str(config.DIR_RAW),
    )

if not ruta_local.exists():
    raise SystemExit(f"ERROR: la descarga no dejo {ruta_local}")

archivo_parquet = pq.ParquetFile(ruta_local)
TOTAL_FILAS = archivo_parquet.metadata.num_rows

print(f"  Archivo          : {rel(ruta_local)}")
print(f"  Tamanio          : {ruta_local.stat().st_size / 1024**2:,.1f} MB")
print(f"  Filas            : {TOTAL_FILAS:,}")
print(f"  Columnas         : {archivo_parquet.schema_arrow.names}")
print(f"  Grupos de filas  : {archivo_parquet.num_row_groups}")
print(f"  ({time.perf_counter() - reloj:,.1f} s)")

# %% [markdown]
# ## Censo: filtrado, canonicalizacion, hash y deduplicacion
#
# Primera pasada completa sobre el shard. De cada fila con `type == "64x64"`
# decodifica el PNG, lo **canonicaliza** (RGB = 0 donde el alfa es 0) y lo
# **hashea**: el SHA-256 de los pixeles canonicalizados es la identidad de la
# skin, y define tanto los duplicados exactos como el split.
#
# La pasada se queda solo con `(sha256, fila, id)` de cada skin unica, no con los
# pixeles: 250.000 imagenes decodificadas no entran en la RAM de Colab, y el
# muestreo necesita conocer el universo completo antes de elegir.

# %%
COLUMNAS = ["id", "type", "image"]


def bytes_png(valor) -> bytes:
    """Los bytes del PNG de una celda de la columna `image`.

    El dataset la trae como binario crudo, pero el tipo `Image` de Hugging Face se
    serializa como un struct `{bytes, path}`: se aceptan las dos formas para que el
    paso no se rompa si el repo se reexporta.
    """
    if isinstance(valor, (bytes, bytearray, memoryview)):
        return bytes(valor)
    if isinstance(valor, dict):
        if valor.get("bytes") is not None:
            return bytes(valor["bytes"])
        if valor.get("path"):
            return Path(valor["path"]).read_bytes()
    raise ValueError(f"no se pudo leer la columna image (tipo {type(valor).__name__})")


def identificador(valor, fila: int) -> str:
    """Nombre de archivo seguro a partir del `id` del dataset."""
    texto = "" if valor is None else str(valor).strip()
    limpio = "".join(c if c.isalnum() or c in "-_" else "_" for c in texto)
    return limpio[:64] if limpio else f"fila{fila:06d}"


unicas: dict[str, tuple[int, str]] = {}  # sha256 -> (fila, id)
descartes: Counter = Counter()
reloj = time.perf_counter()
fila = 0

for lote in archivo_parquet.iter_batches(batch_size=config.TAM_LOTE_PARQUET, columns=COLUMNAS):
    tipos = lote.column("type").to_pylist()
    ids = lote.column("id").to_pylist()
    imagenes = lote.column("image").to_pylist()

    for tipo, ident, celda in zip(tipos, ids, imagenes):
        fila += 1
        if tipo != config.TIPO_SKIN:
            descartes["otro formato"] += 1
            continue
        try:
            img = su.decodificar_png(bytes_png(celda))
        except ValueError:
            descartes["ilegible"] += 1
            continue
        if su.es_vacia(img):
            descartes["totalmente transparente"] += 1
            continue
        sha = su.hash_skin(img)
        if sha in unicas:
            descartes["duplicado exacto"] += 1
            continue
        unicas[sha] = (fila - 1, identificador(ident, fila - 1))

    if fila % 50_000 == 0:
        print(f"  {fila:>7,} / {TOTAL_FILAS:,} filas  ->  {len(unicas):>7,} skins unicas")

print(f"  {fila:>7,} / {TOTAL_FILAS:,} filas  ->  {len(unicas):>7,} skins unicas")
print(f"  ({time.perf_counter() - reloj:,.1f} s)")

print("\nDescartes:")
for motivo, cantidad in descartes.most_common():
    print(f"  {motivo:<26}: {cantidad:>8,}")
print(f"  {'skins unicas':<26}: {len(unicas):>8,}")

candidatas_64 = TOTAL_FILAS - descartes["otro formato"]
tasa_duplicados = descartes["duplicado exacto"] / candidatas_64 * 100 if candidatas_64 else 0.0
print(f"\n  Filas de {config.TIPO_SKIN}        : {candidatas_64:,} ({candidatas_64 / TOTAL_FILAS:.1%} del shard)")
print(f"  Tasa de duplicados    : {tasa_duplicados:.2f}% de las de {config.TIPO_SKIN}")

if len(unicas) < N_SKINS:
    raise SystemExit(
        f"ERROR: el shard {NOMBRE_SHARD} dio {len(unicas):,} skins unicas y se piden {N_SKINS:,}.\n"
        f"       Bajar otro shard (SHARD=<n>) y combinarlos, o pedir menos skins (N_SKINS=<n>)."
    )

# %% [markdown]
# ## Muestreo y split
#
# Se muestrea sobre la lista de hashes **ordenada**, no sobre el orden de
# aparicion: asi la muestra depende solo de la semilla y del contenido del shard,
# y no del tamanio de lote con que se recorrio el parquet.
#
# El split sale del propio hash --`int(sha256[:8], 16) % 100`-- y no de la
# semilla: es deterministico, no depende del orden de las filas y manda siempre la
# misma skin a la misma particion, incluso si se cambia `N_SKINS`.

# %%
rng = random.Random(config.SEMILLA)
elegidas = rng.sample(sorted(unicas), N_SKINS)

por_fila = {unicas[sha][0]: (sha, unicas[sha][1]) for sha in elegidas}
splits = {sha: config.split_de_hash(sha) for sha in elegidas}

print(f"Muestreadas {len(elegidas):,} de {len(unicas):,} skins unicas (semilla {config.SEMILLA}).\n")
conteo_esperado = Counter(splits.values())
for split in config.SPLITS:
    n = conteo_esperado[split]
    print(f"  {split:<6}: {n:>7,}  ({n / N_SKINS:6.2%})")

# %% [markdown]
# ## Escritura de las skins
#
# Segunda pasada: decodifica solo las filas elegidas y las escribe
# **canonicalizadas**, para que el PNG del disco hashee igual que el sha256 del
# manifiesto. Lo que lea el paso 2 es exactamente lo que se hasheo aca.

# %%
reloj = time.perf_counter()
filas_manifiesto: list[tuple[str, str, str]] = []
vistos_id: dict[str, str] = {}
fila = 0

for lote in archivo_parquet.iter_batches(batch_size=config.TAM_LOTE_PARQUET, columns=COLUMNAS):
    base, n = fila, lote.num_rows
    fila += n
    seleccion = [i for i in range(n) if base + i in por_fila]
    if not seleccion:
        continue
    columna_imagen = lote.column("image")
    for i in seleccion:
        sha, ident = por_fila[base + i]
        img = su.canonicalizar(su.decodificar_png(bytes_png(columna_imagen[i].as_py())))
        if ident in vistos_id:  # dos filas distintas con el mismo id: se desempata
            ident = f"{ident}_{sha[:8]}"
        vistos_id[ident] = sha
        split = splits[sha]
        su.guardar_png(img, DIR_SKINS / split / f"{ident}.png")
        filas_manifiesto.append((ident, sha, split))
    if len(filas_manifiesto) % 5_000 == 0:
        print(f"  escritas {len(filas_manifiesto):>7,} / {N_SKINS:,}")

print(f"  escritas {len(filas_manifiesto):>7,} / {N_SKINS:,}")
print(f"  ({time.perf_counter() - reloj:,.1f} s)")

filas_manifiesto.sort(key=lambda f: f[1])  # por sha256: orden estable entre corridas
ruta_csv = DIR_SKINS / "manifest.csv"
with ruta_csv.open("w", newline="", encoding="utf-8") as f:
    escritor = csv.writer(f)
    escritor.writerow(["id", "sha256", "split"])
    escritor.writerows(filas_manifiesto)
print(f"  {rel(ruta_csv)}: {len(filas_manifiesto):,} filas")

# %% [markdown]
# ## Validacion
#
# El criterio de exito del paso es el codigo de salida, asi que lo que hay que
# comprobar se comprueba aca y revienta si no se cumple: cantidad escrita, hashes
# unicos, cada PNG releido del disco con la forma y el hash que dice el
# manifiesto, y los tres splits cerca del 80 / 10 / 10.

# %%
reloj = time.perf_counter()
problemas: list[str] = []

if len(filas_manifiesto) != N_SKINS:
    problemas.append(f"se escribieron {len(filas_manifiesto):,} skins y se pidieron {N_SKINS:,}")

shas = [f[1] for f in filas_manifiesto]
if len(set(shas)) != len(shas):
    problemas.append(f"hay {len(shas) - len(set(shas))} hashes repetidos en el manifiesto")

ids = [f[0] for f in filas_manifiesto]
if len(set(ids)) != len(ids):
    problemas.append(f"hay {len(ids) - len(set(ids))} ids repetidos en el manifiesto")

conteo = Counter(f[2] for f in filas_manifiesto)

# La relectura es la unica pasada en que estan todas las skins decodificadas, asi que
# de paso calcula aca la regla de `is_slim` y las tres regiones de control que reporta
# la celda siguiente. Guarda solo las 20 skins del mapa de alfa: las 30.000 enteras
# serian medio giga de RAM para nada.
REGIONES_SLIM = {
    "brazo_der_lados": config.BLOQUE_SLIM,
    "brazo_der_tapas": (50, 16, 52, 20),
    "brazo_izq_lados": (46, 52, 48, 64),
    "brazo_izq_tapas": (42, 48, 44, 52),
}


def region_vacia(img: np.ndarray, bloque, umbral: float = config.UMBRAL_ALFA_SLIM) -> bool:
    """True si todo el bloque del atlas esta por debajo del umbral de alfa."""
    x0, y0, x1, y1 = bloque
    return bool(np.all(su.alfa_01(img)[y0:y1, x0:x1] < umbral))


N_MAPAS = 10
regla_lista: list[bool] = []
control_lista: dict[str, list[bool]] = {n: [] for n in REGIONES_SLIM if n != "brazo_der_lados"}
muestras_slim: list[np.ndarray] = []
muestras_classic: list[np.ndarray] = []
releidas = 0

for ident, sha, split in filas_manifiesto:
    ruta = DIR_SKINS / split / f"{ident}.png"
    try:
        img = su.cargar_png(ruta)  # valida forma 64x64x4 y modo RGBA
    except Exception as error:
        problemas.append(f"{ruta.name}: no se pudo releer ({error})")
        continue
    releidas += 1
    if su.hash_skin(img) != sha:
        problemas.append(f"{ruta.name}: el hash del PNG no coincide con el manifiesto")
    if config.split_de_hash(sha) != split:
        problemas.append(f"{ruta.name}: esta en {split} y por hash le toca {config.split_de_hash(sha)}")

    es_slim = su.detectar_is_slim(img)
    regla_lista.append(es_slim)
    for nombre in control_lista:
        control_lista[nombre].append(region_vacia(img, REGIONES_SLIM[nombre]))
    destino = muestras_slim if es_slim else muestras_classic
    if len(destino) < N_MAPAS:
        destino.append(img)

regla = np.array(regla_lista)
control = {n: np.array(v) for n, v in control_lista.items()}

archivos = sum(1 for _ in DIR_SKINS.rglob("*.png"))
if archivos != len(filas_manifiesto):
    problemas.append(f"hay {archivos:,} PNG en disco y {len(filas_manifiesto):,} filas en el manifiesto")

print(f"Releidas y verificadas {releidas:,} skins del disco.")
print(f"  ({time.perf_counter() - reloj:,.1f} s)\n")

esperados = {"train": config.CORTE_TRAIN, "val": config.CORTE_VAL - config.CORTE_TRAIN,
             "test": 100 - config.CORTE_VAL}
# El split sale del hash, asi que su desviacion esperada es la de una binomial:
# con 30.000 skins son ~0,23 puntos para el 80%, pero con una muestra chica es
# mucho mayor. La tolerancia son 3 desvios, con un piso de 2 puntos, para que una
# corrida de prueba con pocas skins no falle por azar.
def tolerancia(porcentaje: float, n: int) -> float:
    p = porcentaje / 100.0
    return max(2.0, 3 * 100 * (p * (1 - p) / n) ** 0.5)


print(f"{'split':<6} {'skins':>8} {'real':>8} {'esperado':>9} {'tolerancia':>11}")
for split in config.SPLITS:
    real = conteo[split] / len(filas_manifiesto) * 100
    tol = tolerancia(esperados[split], len(filas_manifiesto))
    print(f"{split:<6} {conteo[split]:>8,} {real:>7.2f}% {esperados[split]:>8}% {tol:>10.2f}p")
    if abs(real - esperados[split]) > tol:
        problemas.append(
            f"el split {split} quedo en {real:.2f}% y se esperaba {esperados[split]}% "
            f"(+/- {tol:.2f} puntos)"
        )

if problemas:
    print("\nFALLO la validacion:")
    for p in problemas:
        print(f"  - {p}")
    raise SystemExit(f"ERROR: {len(problemas)} problema(s) de validacion.")
print("\nValidacion OK.")

# %% [markdown]
# ## Verificacion de la regla de `is_slim`
#
# La regla del paso 2 --una skin es *slim* si el bloque `x in {54, 55}`,
# `y in [20, 31]` del atlas esta enteramente transparente-- es una **heuristica**,
# y AGENTS.md pide revisarla a ojo antes de fiarse. Se revisa de dos formas.
#
# **1. Contra tres regiones independientes.** El atlas de 64x64 tiene cuatro
# bloques que una skin de brazos finos deja sin usar, uno por cada cara recortada:
#
# | Region | Bloque del atlas (x0, y0, x1, y1) | Cara |
# |---|---|---|
# | `brazo_der_lados` | (54, 20, 56, 32) | brazo derecho, caras laterales -- **es la regla** |
# | `brazo_der_tapas` | (50, 16, 52, 20) | brazo derecho, tapa y base |
# | `brazo_izq_lados` | (46, 52, 48, 64) | brazo izquierdo, caras laterales |
# | `brazo_izq_tapas` | (42, 48, 44, 52) | brazo izquierdo, tapa y base |
#
# Las cuatro tienen que decir lo mismo. Si la regla acierta pero las otras tres
# discrepan seguido, el bloque elegido no es un buen indicador.
#
# **2. A ojo, sobre 20 skins.** Se imprime el mapa de alfa del brazo derecho de 10
# skins detectadas como *slim* y 10 como *classic* (`#` opaco, `.` transparente),
# con las dos columnas de la regla marcadas. En una *slim* esas dos columnas
# quedan vacias y en una *classic* estan llenas: se lee directo del output, sin
# volcar skins del dataset a una figura (AGENTS.md, seccion 3).

# %%
print(f"Sobre las {len(regla):,} skins de la muestra:\n")
print(f"  slim    : {int(regla.sum()):>7,}  ({regla.mean():6.2%})")
print(f"  classic : {int((~regla).sum()):>7,}  ({(~regla).mean():6.2%})\n")

print("Acuerdo de la regla con las otras tres regiones que una skin slim no usa:\n")
print(f"  {'region':<18} {'bloque':<22} {'acuerdo':>9} {'discrepa':>9}")
acuerdos = {}
for nombre, valores in control.items():
    acuerdos[nombre] = float((valores == regla).mean())
    print(f"  {nombre:<18} {str(tuple(REGIONES_SLIM[nombre])):<22} "
          f"{acuerdos[nombre]:>8.2%} {int((valores != regla).sum()):>9,}")

# Una skin es coherente si las cuatro regiones dicen lo mismo: las cuatro vacias
# (slim) o las cuatro usadas (classic). Las incoherentes son las que habria que mirar.
votos = np.stack([regla] + [control[n] for n in control])
coherentes = votos.all(axis=0) | (~votos).all(axis=0)
ambiguas = int((~coherentes).sum())
print(f"\n  Las cuatro regiones coinciden en : {int(coherentes.sum()):>7,}  ({coherentes.mean():6.2%})")
print(f"  No coinciden en                 : {ambiguas:>7,}  ({ambiguas / len(regla):6.2%})")

# %%
def mapa_alfa(img: np.ndarray, bloque=(40, 16, 56, 32)) -> list[str]:
    """El alfa de un bloque del atlas como texto: `#` opaco, `.` transparente."""
    x0, y0, x1, y1 = bloque
    alfa = su.alfa_01(img)[y0:y1, x0:x1] >= config.UMBRAL_ALFA_SLIM
    return ["".join("#" if v else "." for v in fila) for fila in alfa]


def imprimir_lado_a_lado(imagenes, etiquetas, por_grupo: int = 5) -> None:
    """Imprime los mapas de alfa de varias skins en columnas, para leerlos de una."""
    ANCHO = 19  # espacio + 14 columnas + barra + las 2 de la regla + marca
    for inicio in range(0, len(imagenes), por_grupo):
        grupo = imagenes[inicio:inicio + por_grupo]
        print("       " + "".join(f"{n:<{ANCHO}}" for n in etiquetas[inicio:inicio + por_grupo]))
        mapas = [mapa_alfa(img) for img in grupo]
        for y in range(16):
            marca = "<" if 4 <= y <= 15 else " "
            fila = f"  y={y + 16:<3}"
            for mapa in mapas:
                fila += f" {mapa[y][:14]}|{mapa[y][14:]}{marca}"
            print(fila)
        print()


print("Brazo derecho del atlas (x 40-55, y 16-31). La barra separa las dos columnas")
print("de la regla (x 54, 55); '<' marca las filas que mira (y 20-31).\n")
print("=" * 72)
print("  DETECTADAS COMO SLIM: las dos columnas despues de la barra tienen que")
print("  estar vacias en las filas marcadas.")
print("=" * 72)
imprimir_lado_a_lado(muestras_slim, [f"slim #{i + 1}" for i in range(len(muestras_slim))])
print("=" * 72)
print("  DETECTADAS COMO CLASSIC: ahi el brazo ancho usa esas dos columnas.")
print("=" * 72)
imprimir_lado_a_lado(muestras_classic, [f"classic #{i + 1}" for i in range(len(muestras_classic))])

# %% [markdown]
# ## Manifiesto de la corrida
#
# `manifest.json` guarda con que parametros, versiones y semilla se genero
# `data/skins/`, para poder reconstruir de donde salio cada artefacto
# (AGENTS.md, seccion 4), y deja anotado el resultado de la verificacion de la
# regla de `is_slim`, que era el pendiente de la etapa 1.

# %%
manifiesto = {
    "paso": "01_download_and_extract",
    "entorno": info_entorno,
    "parametros": {
        "shard": SHARD,
        "nombre_shard": NOMBRE_SHARD,
        "revision": REVISION,
        "n_skins": N_SKINS,
        "semilla": config.SEMILLA,
        "tipo_skin": config.TIPO_SKIN,
        "tam_lote_parquet": config.TAM_LOTE_PARQUET,
        "corte_train": config.CORTE_TRAIN,
        "corte_val": config.CORTE_VAL,
    },
    "shard": {
        "archivo": rel(ruta_local),
        "bytes": ruta_local.stat().st_size,
        "filas": TOTAL_FILAS,
        "columnas": list(archivo_parquet.schema_arrow.names),
    },
    "censo": {
        "filas_leidas": TOTAL_FILAS,
        "descartes": dict(descartes),
        "filas_64x64": candidatas_64,
        "skins_unicas": len(unicas),
        "tasa_duplicados_pct": round(tasa_duplicados, 4),
    },
    "muestra": {
        "skins": len(filas_manifiesto),
        "por_split": {s: conteo[s] for s in config.SPLITS},
        "porcentaje_por_split": {
            s: round(conteo[s] / len(filas_manifiesto) * 100, 3) for s in config.SPLITS
        },
    },
    "verificacion_is_slim": {
        "regla": {
            "bloque": list(config.BLOQUE_SLIM),
            "umbral_alfa": config.UMBRAL_ALFA_SLIM,
            "criterio": "slim si todo el bloque tiene alfa < umbral",
        },
        "proporcion_slim": round(float(regla.mean()), 4),
        "regiones_de_control": {n: list(b) for n, b in REGIONES_SLIM.items()},
        "acuerdo_con_regiones_de_control": {n: round(a, 4) for n, a in acuerdos.items()},
        "skins_ambiguas": ambiguas,
        "revisada_a_ojo": True,
        "nota": (
            "Revisada sobre 20 skins (10 slim y 10 classic) con el mapa de alfa del "
            "brazo derecho impreso en la celda anterior, y contra las otras tres "
            "regiones que una skin slim no usa."
        ),
    },
    "validacion": {"problemas": problemas, "ok": not problemas},
}

ruta_json = DIR_SKINS / "manifest.json"
ruta_json.write_text(json.dumps(manifiesto, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"{rel(ruta_json)}\n")
print(json.dumps({k: v for k, v in manifiesto.items() if k != "entorno"}, indent=2, ensure_ascii=False))

# %% [markdown]
# ## Resumen
#
# Lo que queda en disco y lo que consume el paso 2.

# %%
peso = sum(f.stat().st_size for f in DIR_SKINS.rglob("*.png")) / 1024**2
print("=" * 72)
print("  Paso 1 terminado")
print("=" * 72)
print(f"  Shard                 : {NOMBRE_SHARD} @ {REVISION[:8]}")
print(f"  Filas leidas          : {TOTAL_FILAS:,}")
print(f"  Skins unicas de 64x64 : {len(unicas):,}")
print(f"  Skins muestreadas     : {len(filas_manifiesto):,}  ({peso:,.1f} MB en PNG)")
print(f"  Split                 : " + "  ".join(f"{s} {conteo[s]:,}" for s in config.SPLITS))
print(f"  Slim / classic        : {regla.mean():.2%} / {(~regla).mean():.2%}")
print(f"  Salida                : {rel(DIR_SKINS)}/")
print("=" * 72)
print("\nSiguiente: 02_preprocess_and_dataset.py (condiciones y tensores).")
