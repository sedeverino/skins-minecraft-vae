# %%
"""
Paso 2 - Condiciones y tensores de entrenamiento.

Convierte las skins que dejo el paso 1 en los tensores que consume el paso 3, y
calcula la condicion de cada una: `[is_slim, mean_r, mean_g, mean_b]`. El split ya
viene hecho --sale del hash en el paso 1-- y aca no se re-splitea ni se mezclan
particiones.

Contrato
--------
Lee    : data/skins/<split>/<id>.png    las skins canonicalizadas
         data/skins/manifest.csv        id, sha256, split (es el orden autoritativo)
         data/skins/manifest.json       para comparar los conteos
Escribe: data/processed/<split>.pt      imagenes, condiciones, ids, campos
         data/processed/manifest.json   parametros, conteos, proporcion slim e histogramas
         data/processed/condiciones.png figura de la distribucion de la condicion

No pisa destinos: si `data/processed/` existe, aborta (AGENTS.md, seccion 4).

Parametros (variables de entorno, con default en `config.py`)
-------------------------------------------------------------
DIR_SKINS      carpeta de entrada                        (default data/skins)
DIR_PROCESSED  carpeta de salida                         (default data/processed)
N_MAX          tope de skins por split, para probar      (default sin tope)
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
import time
from collections import Counter

import matplotlib

if "ipykernel" not in sys.modules:  # como script no hay ventana que mostrar
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config
import model_utils as mu
import skin_utils as su

info_entorno = config.imprimir_entorno()

# %% [markdown]
# ## Parametros

# %%
DIR_SKINS = Path(config.env_str("DIR_SKINS", str(config.DIR_SKINS)))
DIR_PROCESSED = Path(config.env_str("DIR_PROCESSED", str(config.DIR_PROCESSED)))
N_MAX = config.env_int("N_MAX", 0) or None


def rel(ruta: Path) -> str:
    """La ruta relativa a la raiz del repo, o absoluta si cae afuera."""
    try:
        return Path(ruta).resolve().relative_to(config.RAIZ).as_posix()
    except ValueError:
        return str(ruta)


print(f"  Entrada          : {rel(DIR_SKINS)}")
print(f"  Salida           : {rel(DIR_PROCESSED)}")
print(f"  Tope por split   : {N_MAX if N_MAX else 'sin tope'}")
print(f"  Condicion        : {config.CAMPOS_CONDICION}")
print(f"  Umbral de alfa   : {config.UMBRAL_ALFA_SLIM}")
print(f"  Bloque slim      : {config.BLOQUE_SLIM}")

config.fijar_semillas()
config.exigir_destino_libre(DIR_PROCESSED)

if not (DIR_SKINS / "manifest.csv").exists():
    raise SystemExit(f"ERROR: falta {rel(DIR_SKINS / 'manifest.csv')}: hay que correr antes el paso 1.")

# %% [markdown]
# ## Lectura del manifiesto del paso 1
#
# El `manifest.csv` es el **orden autoritativo**: viene ordenado por `sha256`, asi
# que el orden de las filas dentro de cada `.pt` no depende de como el sistema de
# archivos liste la carpeta. Dos corridas sobre las mismas skins dan el mismo
# tensor, fila por fila.
#
# De paso se verifica lo que la etapa pide sobre el split: que ninguna skin
# aparezca en dos particiones y que la particion de cada una sea la que le toca por
# su hash. El paso 1 ya lo valido, pero esto es lo que consume el paso 2 y se
# comprueba de nuevo aca: es barato y es el contrato entre los dos pasos.

# %%
with (DIR_SKINS / "manifest.csv").open(encoding="utf-8") as f:
    filas = list(csv.DictReader(f))

print(f"{len(filas):,} filas en el manifiesto del paso 1.")

problemas: list[str] = []
hashes: dict[str, str] = {}
for fila in filas:
    sha, split = fila["sha256"], fila["split"]
    if sha in hashes:
        problemas.append(f"el hash {sha[:12]} aparece en {hashes[sha]} y en {split}")
    hashes[sha] = split
    if config.split_de_hash(sha) != split:
        problemas.append(f"{fila['id']}: esta en {split} y por hash le toca {config.split_de_hash(sha)}")

por_split: dict[str, list[dict]] = {s: [] for s in config.SPLITS}
for fila in filas:
    por_split[fila["split"]].append(fila)
if N_MAX:
    por_split = {s: v[:N_MAX] for s, v in por_split.items()}

print(f"  hashes unicos            : {len(hashes):,}")
print(f"  hashes en dos particiones: {sum(1 for p in problemas if 'aparece en' in p)}")
print(f"  splits mal asignados     : {sum(1 for p in problemas if 'le toca' in p)}")
for split in config.SPLITS:
    print(f"  {split:<6}: {len(por_split[split]):>7,}")

if problemas:
    for p in problemas[:10]:
        print(f"  - {p}")
    raise SystemExit(f"ERROR: el manifiesto del paso 1 tiene {len(problemas)} problema(s).")

# %% [markdown]
# ## Calculo de la condicion y armado de los tensores
#
# Una pasada por split. De cada PNG salen dos cosas:
#
# * la **imagen**, que va al tensor `(N, 4, 64, 64)` en `uint8` y en orden CHW, que
#   es lo que espera PyTorch. Se guarda en `uint8` y no en `float32` porque ocupa
#   la cuarta parte --375 MiB contra 1,5 GiB para train-- y la conversion a 0-1 es
#   barata al lado del forward: la hace `SkinsDataset.__getitem__`.
# * la **condicion** `(4,)` en `float32`:
#
# | Campo | Como sale |
# |---|---|
# | `is_slim` | 1 si todo el bloque `x in {54, 55}`, `y in [20, 31]` tiene alfa por debajo de 0,5 |
# | `mean_r`, `mean_g`, `mean_b` | color medio de la skin **ponderado por alfa**, en 0-1 |
#
# El color medio se pondera por alfa porque la mitad del atlas suele estar vacia:
# un promedio plano mediria sobre todo cuanta transparencia tiene la skin, no de
# que color es. Las dos se calculan con las funciones de `skin_utils.py`, que son
# las **mismas** que usan el paso 4 y la app para medir lo generado.
#
# **No hay data augmentation.** Un espejado o una rotacion del atlas no produce una
# skin valida: cada region tiene un significado fijo --cabeza, torso, brazo
# derecho-- y espejar la imagen mezcla las caras entre si (AGENTS.md, seccion 3).

# %%
reloj = time.perf_counter()
datos: dict[str, dict] = {}

for split in config.SPLITS:
    registros = por_split[split]
    n = len(registros)
    imagenes = np.empty((n, config.CANALES, config.ALTO, config.ANCHO), dtype=np.uint8)
    condiciones = np.empty((n, config.DIM_CONDICION), dtype=np.float32)
    ids: list[str] = []

    for i, fila in enumerate(registros):
        img = su.cargar_png(DIR_SKINS / split / f"{fila['id']}.png")
        imagenes[i] = img.transpose(2, 0, 1)
        condiciones[i] = su.condicion(img)
        ids.append(fila["id"])

    datos[split] = {
        "imagenes": torch.from_numpy(imagenes),
        "condiciones": torch.from_numpy(condiciones),
        "ids": ids,
        "campos": list(config.CAMPOS_CONDICION),
    }
    mb = imagenes.nbytes / 1024**2
    print(f"  {split:<6}: {n:>7,} skins  ->  imagenes {tuple(imagenes.shape)} uint8 ({mb:,.0f} MB)"
          f"  condiciones {tuple(condiciones.shape)} float32")

print(f"  ({time.perf_counter() - reloj:,.1f} s)")

# %% [markdown]
# ## Distribucion de la condicion
#
# Es la exploracion que pide la etapa: cuantas skins *slim* hay en cada particion y
# como se reparte el color medio. Importa por dos razones. La proporcion de *slim*
# es el balance de clases de lo que mide el paso 4; y si el color medio estuviera
# concentrado en un punto, condicionar por color no aportaria control.

# %%
resumen: dict[str, dict] = {}
BINS = 32
bordes = np.linspace(0.0, 1.0, BINS + 1)

for split in config.SPLITS:
    c = datos[split]["condiciones"].numpy()
    slim = c[:, 0]
    rgb = c[:, 1:]
    resumen[split] = {
        "skins": int(len(c)),
        "slim": int(slim.sum()),
        "proporcion_slim": round(float(slim.mean()), 4),
        "color_medio": {
            canal: {
                "media": round(float(rgb[:, j].mean()), 4),
                "desvio": round(float(rgb[:, j].std()), 4),
                "min": round(float(rgb[:, j].min()), 4),
                "max": round(float(rgb[:, j].max()), 4),
            }
            for j, canal in enumerate(("r", "g", "b"))
        },
        "histograma_color_medio": {
            canal: np.histogram(rgb[:, j], bins=bordes)[0].tolist()
            for j, canal in enumerate(("r", "g", "b"))
        },
    }

print(f"{'split':<6} {'skins':>8} {'slim':>8} {'%slim':>8}   color medio (media +/- desvio, 0-1)")
for split in config.SPLITS:
    r = resumen[split]
    cm = r["color_medio"]
    print(f"{split:<6} {r['skins']:>8,} {r['slim']:>8,} {r['proporcion_slim']:>7.2%}   "
          + "  ".join(f"{k}={cm[k]['media']:.3f}+/-{cm[k]['desvio']:.3f}" for k in ("r", "g", "b")))

# %% [markdown]
# La proporcion de *slim* tiene que ser parecida en los tres splits: el reparto es
# por hash, que no sabe nada de la condicion, asi que una diferencia grande seria
# senial de que algo se mezclo.

# %%
p_global = sum(resumen[s]["slim"] for s in config.SPLITS) / sum(resumen[s]["skins"] for s in config.SPLITS)
print(f"Proporcion de slim global: {p_global:.2%}\n")
for split in config.SPLITS:
    r = resumen[split]
    desvio = 3 * (p_global * (1 - p_global) / r["skins"]) ** 0.5
    delta = r["proporcion_slim"] - p_global
    marca = "ok" if abs(delta) <= max(desvio, 0.02) else "REVISAR"
    print(f"  {split:<6}: {r['proporcion_slim']:.2%}  (global {delta:+.2%}, "
          f"tolerancia +/-{max(desvio, 0.02):.2%})  {marca}")
    if marca == "REVISAR":
        problemas.append(f"la proporcion de slim de {split} se aparta {delta:+.2%} de la global")

# %% [markdown]
# ## Figura: la condicion de un vistazo
#
# Tres paneles: el histograma del color medio por canal, la proporcion de *slim*
# por split, y la paleta --el color medio de 512 skins de train, ordenado por
# luminancia--. El tercero es lo que hace concreto que condicionar por color medio
# sirva: si la franja fuera de un solo tono, no habria nada que controlar.
#
# La figura resume **estadistica de la condicion**, no skins: el proyecto no
# publica volcados del dataset (AGENTS.md, seccion 3), y el color medio es un pixel
# de informacion por skin.

# %%
DIR_PROCESSED.mkdir(parents=True, exist_ok=True)
fig, ejes = plt.subplots(1, 3, figsize=(15, 3.6))
centros = (bordes[:-1] + bordes[1:]) / 2

for canal, color in zip(("r", "g", "b"), ("#c0392b", "#27ae60", "#2980b9")):
    total = np.zeros(BINS)
    for split in config.SPLITS:
        total += np.array(resumen[split]["histograma_color_medio"][canal])
    ejes[0].plot(centros, total / total.sum(), color=color, label=canal, linewidth=1.8)
ejes[0].set(title="Color medio ponderado por alfa", xlabel="valor del canal (0-1)",
            ylabel="fraccion de skins", xlim=(0, 1))
ejes[0].legend(title="canal")

proporciones = [resumen[s]["proporcion_slim"] * 100 for s in config.SPLITS]
barras = ejes[1].bar(config.SPLITS, proporciones, color="#8e44ad", width=0.55)
ejes[1].bar_label(barras, fmt="%.1f%%", padding=2)
ejes[1].axhline(p_global * 100, color="#2c3e50", linestyle="--", linewidth=1,
                label=f"global {p_global:.1%}")
ejes[1].set(title="Skins slim por split", ylabel="% slim",
            ylim=(0, max(proporciones) * 1.35))
ejes[1].legend()

rgb_train = datos["train"]["condiciones"].numpy()[:, 1:]
n_paleta = min(512, len(rgb_train))
orden = np.argsort(rgb_train[:n_paleta] @ np.array([0.2126, 0.7152, 0.0722]))
ejes[2].imshow(rgb_train[:n_paleta][orden].reshape(1, n_paleta, 3), aspect="auto",
               extent=(0, n_paleta, 0, 1))
ejes[2].set(title=f"Paleta: color medio de {n_paleta} skins de train", xlabel="skins (por luminancia)",
            yticks=[])

fig.tight_layout()
ruta_figura = DIR_PROCESSED / "condiciones.png"
fig.savefig(ruta_figura, dpi=130, bbox_inches="tight")
print(f"{rel(ruta_figura)}")
plt.show()

# %% [markdown]
# ## Escritura de los tensores
#
# Un archivo por split, cada uno un diccionario de **tipos simples**: tensores y
# listas de strings, no un objeto `Dataset` pickleado. `torch.load` usa
# `weights_only=True` por defecto y un objeto arbitrario no carga sin bajar esa
# guarda, que es precisamente lo que no se quiere hacer en la app (AGENTS.md,
# seccion 4). Quien arma el `Dataset` es `cargar_split()`, en `model_utils.py`.

# %%
reloj = time.perf_counter()
for split in config.SPLITS:
    ruta = DIR_PROCESSED / f"{split}.pt"
    torch.save(datos[split], ruta)
    print(f"  {rel(ruta):<36} {ruta.stat().st_size / 1024**2:>8,.1f} MB")
print(f"  ({time.perf_counter() - reloj:,.1f} s)")

# %% [markdown]
# ## Validacion
#
# El criterio de exito es el codigo de salida, asi que todo lo que hay que
# comprobar se comprueba aca. Lo importante es la **vuelta completa**: se relee
# cada `.pt` con `cargar_split()` --la funcion que van a usar los pasos 3 y 4-- y
# se vuelve a calcular la condicion desde el tensor releido, para comprobar que da
# lo mismo que se guardo. Si la conversion HWC -> CHW estuviera al reves, o el alfa
# en otro canal, este chequeo lo ve y ningun otro.

# %%
reloj = time.perf_counter()

# `is_slim` es un booleano y tiene que dar exacto. El color medio, no: es una suma
# de 4.096 terminos en float32, y `numpy.sum` suma por pares en un orden que depende
# del layout de memoria del array. El array que sale del PNG y el que vuelve del
# tensor tienen los mismos bytes pero distintos strides, asi que la suma acumula el
# error en otro orden y las dos cuentas difieren en ~1e-5. Exigir igualdad bit a bit
# seria exigir algo que float32 no promete; 1e-4 sobre un canal en 0-1 es 0,03 de un
# nivel de 0-255, muy por debajo de lo que cambia algo.
TOLERANCIA_COLOR = 1e-4

for split in config.SPLITS:
    ds = mu.cargar_split(split, DIR_PROCESSED)
    esperado = datos[split]

    if len(ds) != esperado["imagenes"].shape[0]:
        problemas.append(f"{split}: cargar_split devolvio {len(ds)} y se guardaron {esperado['imagenes'].shape[0]}")
    if ds.ids != esperado["ids"]:
        problemas.append(f"{split}: los ids releidos no coinciden con los guardados")
    if ds.imagenes.dtype != torch.uint8:
        problemas.append(f"{split}: las imagenes quedaron en {ds.imagenes.dtype} y no en uint8")
    if tuple(ds.imagenes.shape[1:]) != (config.CANALES, config.ALTO, config.ANCHO):
        problemas.append(f"{split}: forma {tuple(ds.imagenes.shape)} inesperada")
    if ds.condiciones.dtype != torch.float32 or ds.condiciones.shape[1] != config.DIM_CONDICION:
        problemas.append(f"{split}: condiciones {ds.condiciones.dtype} {tuple(ds.condiciones.shape)} inesperadas")

    c = ds.condiciones.numpy()
    if not np.isin(c[:, 0], (0.0, 1.0)).all():
        problemas.append(f"{split}: is_slim tiene valores que no son 0 ni 1")
    if c[:, 1:].min() < 0.0 or c[:, 1:].max() > 1.0:
        problemas.append(f"{split}: el color medio se fue de 0-1")

    # El item del Dataset tiene que ser float32 en 0-1, que es lo que recibe el modelo
    imagen, condicion = ds[0]
    if imagen.dtype != torch.float32 or float(imagen.min()) < 0.0 or float(imagen.max()) > 1.0:
        problemas.append(f"{split}: el item del Dataset no es float32 en 0-1")

    # La vuelta completa: recalcular la condicion desde el tensor releido
    paso = max(1, len(ds) // 500)
    peor_color, slim_distinto, revisadas = 0.0, 0, 0
    for i in range(0, len(ds), paso):
        img = mu.tensor_a_imagen(ds[i][0])
        recalculada = su.condicion(img)
        revisadas += 1
        peor_color = max(peor_color, float(np.abs(recalculada[1:] - c[i, 1:]).max()))
        if recalculada[0] != c[i, 0]:
            slim_distinto += 1
    if slim_distinto:
        problemas.append(f"{split}: is_slim no coincide en {slim_distinto} de {revisadas} skins releidas")
    if peor_color > TOLERANCIA_COLOR:
        problemas.append(f"{split}: el color medio recalculado se aparta {peor_color:.2e} de lo guardado")

    # Y que el DataLoader entregue un batch de la forma que espera el paso 3
    lote_x, lote_c = next(iter(mu.crear_dataloader(ds, tam_batch=min(8, len(ds)), mezclar=False)))
    print(f"  {split:<6}: {len(ds):>7,} skins  item {tuple(imagen.shape)} {imagen.dtype}  "
          f"batch {tuple(lote_x.shape)} + {tuple(lote_c.shape)}  |  releidas {revisadas}: "
          f"is_slim exacto, color max |delta| = {peor_color:.1e}")

print(f"  ({time.perf_counter() - reloj:,.1f} s)")

if problemas:
    print("\nFALLO la validacion:")
    for p in problemas:
        print(f"  - {p}")
    raise SystemExit(f"ERROR: {len(problemas)} problema(s) de validacion.")
print("\nValidacion OK.")

# %% [markdown]
# ## Un batch con su condicion
#
# Lo ultimo que pide la etapa: mirar un batch junto a su condicion para confirmar
# que todo es coherente. Se imprime en texto --id, `is_slim`, color medio en hexa y
# su mapa de alfa en la columna de la regla-- porque asi se puede verificar
# **cada numero contra la imagen de la que salio**, que es mas de lo que permitiria
# una grilla de miniaturas.

# %%
ds = mu.cargar_split("train", DIR_PROCESSED)
cargador = mu.crear_dataloader(ds, tam_batch=12, mezclar=True)
lote_x, lote_c = next(iter(cargador))

print(f"batch: imagenes {tuple(lote_x.shape)} {lote_x.dtype} en [{lote_x.min():.2f}, {lote_x.max():.2f}]")
print(f"       condiciones {tuple(lote_c.shape)} {lote_c.dtype}\n")
print(f"  {'#':>2}  {'is_slim':<8} {'color medio':<12} {'opacidad':>9}  {'bloque de la regla'}")
print(f"  {'':>2}  {'':<8} {'(hexa)':<12} {'media':>9}  {'(x 54 y 55, y 20-31)'}")

for i in range(len(lote_x)):
    img = mu.tensor_a_imagen(lote_x[i])
    c = lote_c[i].numpy()
    hexa = su.rgb01_a_hex(c[1:])
    opacidad = float(su.alfa_01(img).mean())
    x0, y0, x1, y1 = config.BLOQUE_SLIM
    bloque = su.alfa_01(img)[y0:y1, x0:x1]
    mapa = "".join("#" if v else "." for v in (bloque >= config.UMBRAL_ALFA_SLIM).ravel())
    coincide = su.detectar_is_slim(img) == bool(c[0])
    print(f"  {i:>2}  {'slim' if c[0] else 'classic':<8} {hexa:<12} {opacidad:>8.1%}  "
          f"{mapa}  {'ok' if coincide else 'NO COINCIDE'}")

# %% [markdown]
# Las dos columnas de la derecha son la verificacion: el mapa de alfa del bloque de
# la regla (24 pixeles, leidos por filas) tiene que estar vacio exactamente en las
# skins marcadas como *slim*, y `ok` dice que la condicion guardada coincide con la
# que se vuelve a detectar en la imagen.

# %% [markdown]
# ## Manifiesto de la corrida

# %%
manifiesto = {
    "paso": "02_preprocess_and_dataset",
    "entorno": info_entorno,
    "parametros": {
        "dir_skins": rel(DIR_SKINS),
        "n_max": N_MAX,
        "semilla": config.SEMILLA,
        "campos_condicion": list(config.CAMPOS_CONDICION),
        "bloque_slim": list(config.BLOQUE_SLIM),
        "umbral_alfa_slim": config.UMBRAL_ALFA_SLIM,
        "data_augmentation": False,
    },
    "entrada": {
        "manifiesto_paso1": rel(DIR_SKINS / "manifest.csv"),
        "filas": len(filas),
    },
    "salida": {
        split: {
            "archivo": f"{split}.pt",
            "bytes": (DIR_PROCESSED / f"{split}.pt").stat().st_size,
            "imagenes": list(datos[split]["imagenes"].shape),
            "dtype_imagenes": "uint8",
            "condiciones": list(datos[split]["condiciones"].shape),
            "dtype_condiciones": "float32",
        }
        for split in config.SPLITS
    },
    "condicion": resumen,
    "bordes_histograma": bordes.round(6).tolist(),
    "proporcion_slim_global": round(float(p_global), 4),
    "validacion": {"problemas": problemas, "ok": not problemas},
}

ruta_json = DIR_PROCESSED / "manifest.json"
ruta_json.write_text(json.dumps(manifiesto, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"{rel(ruta_json)}\n")
print(json.dumps({k: v for k, v in manifiesto.items()
                  if k not in ("entorno", "condicion", "bordes_histograma")},
                 indent=2, ensure_ascii=False))

# %% [markdown]
# ## Resumen

# %%
peso = sum((DIR_PROCESSED / f"{s}.pt").stat().st_size for s in config.SPLITS) / 1024**2
print("=" * 72)
print("  Paso 2 terminado")
print("=" * 72)
print(f"  Skins procesadas      : {sum(resumen[s]['skins'] for s in config.SPLITS):,}")
print("  Split                 : " + "  ".join(f"{s} {resumen[s]['skins']:,}" for s in config.SPLITS))
print(f"  Condicion             : {', '.join(config.CAMPOS_CONDICION)}")
print(f"  Proporcion slim       : {p_global:.2%}")
print(f"  Tensores              : {peso:,.0f} MB en {len(config.SPLITS)} archivos")
print(f"  Salida                : {rel(DIR_PROCESSED)}/")
print("=" * 72)
print("\nSiguiente: 03_train.py (fine-tuning del encoder resnet18).")
