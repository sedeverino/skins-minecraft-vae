# %%
"""
Paso 4 - Evaluacion del modelo entrenado.

Unico lugar del pipeline donde se abre el conjunto de PRUEBA, y una sola vez por
modelo candidato (AGENTS.md, seccion 8). Mide tres cosas distintas: que tan bien
reconstruye, cuanta informacion usa el latente, y si respeta la condicion que se
le pide al generar.

Contrato
--------
Lee    : data/checkpoints/<corrida>/mejor.pt      el modelo entrenado (paso 3)
         data/checkpoints/<corrida>/manifest.json para comparar con validacion
         data/processed/test.pt                   las skins de prueba (paso 2)
Escribe: data/results/metrics.json                todas las metricas y el entorno
         data/results/reconstrucciones.png        original arriba, reconstruccion abajo
         data/results/muestras.png                generadas por condicion
         data/results/interpolacion.png           secuencia entre dos skins reales
         data/results/matriz_confusion.png        is_slim pedido vs detectado

No pisa destinos: si `data/results/` existe, aborta (AGENTS.md, seccion 4).

Parametros (variables de entorno, con default en `config.py`)
-------------------------------------------------------------
CORRIDA        carpeta del checkpoint a evaluar          (default finetune)
DIR_PROCESSED  carpeta de los tensores                   (default data/processed)
DIR_RESULTS    carpeta de salida                         (default data/results)
N_MUESTRAS     skins generadas para medir is_slim        (default 2000)
TAM_BATCH      tamano de batch del recorrido de prueba   (default 128)
N_MAX          tope de skins de prueba, para probar      (default sin tope)
"""

# %% [markdown]
# ## Arranque
#
# Celda idempotente: deja el directorio de trabajo en `dev/` corra esto como
# script, como notebook local, en Colab o en Kaggle (AGENTS.md, seccion 5).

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
        os.system("pip install -q pillow pyarrow huggingface_hub scikit-learn")
        if EN_KAGGLE:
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
import json
import time

import matplotlib

if "ipykernel" not in sys.modules:  # como script no hay ventana que mostrar
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

import config
import model_utils as mu
import skin_utils as su

info_entorno = config.imprimir_entorno()

# %% [markdown]
# ## Parametros

# %%
CORRIDA = config.env_str("CORRIDA", "finetune")
DIR_PROCESSED = Path(config.env_str("DIR_PROCESSED", str(config.DIR_PROCESSED)))
DIR_RESULTS = Path(config.env_str("DIR_RESULTS", str(config.DIR_RESULTS)))
N_MUESTRAS = config.env_int("N_MUESTRAS", config.N_MUESTRAS_EVAL)
TAM_BATCH = config.env_int("TAM_BATCH", config.TAM_BATCH)
N_MAX = config.env_int("N_MAX", 0) or None

DIR_CORRIDA = Path(config.env_str("DIR_CHECKPOINTS", str(config.DIR_CHECKPOINTS))) / CORRIDA


def rel(ruta: Path) -> str:
    """La ruta relativa a la raiz del repo, o absoluta si cae afuera."""
    try:
        return Path(ruta).resolve().relative_to(config.RAIZ).as_posix()
    except ValueError:
        return str(ruta)


config.fijar_semillas(config.SEMILLA)

print(f"  Corrida a evaluar : {CORRIDA}  ({rel(DIR_CORRIDA)})")
print(f"  Skins generadas   : {N_MUESTRAS:,} (mitad classic, mitad slim)")
print(f"  Tam. de batch     : {TAM_BATCH}")
print(f"  Tope de prueba    : {N_MAX if N_MAX else 'sin tope'}")
print(f"  Salida            : {rel(DIR_RESULTS)}")

# %% [markdown]
# ## El conjunto de prueba se abre una sola vez
#
# Elegir modelo o hiperparametros mirando prueba invalida la evaluacion: el paso 3
# selecciono su mejor epoch con **validacion**, y aca recien se mide prueba. Si hay
# que volver a evaluar otra corrida, se corre este paso de nuevo apuntando a otra
# carpeta con `CORRIDA`, no se eligen cosas comparando numeros de prueba.

# %%
config.exigir_destino_libre(DIR_RESULTS)

if not (DIR_CORRIDA / "mejor.pt").exists():
    raise SystemExit(
        f"ERROR: falta {rel(DIR_CORRIDA / 'mejor.pt')}.\n"
        f"       Corre el paso 3 (python 03_train.py) o pasa CORRIDA=<carpeta>.\n"
        f"       Carpetas disponibles: "
        f"{sorted(p.name for p in DIR_CORRIDA.parent.glob('*') if p.is_dir()) or 'ninguna'}"
    )
if not (DIR_PROCESSED / "test.pt").exists():
    raise SystemExit(
        f"ERROR: falta {rel(DIR_PROCESSED / 'test.pt')}. Corre el paso 2 primero."
    )

# %% [markdown]
# ## El modelo y las skins de prueba

# %%
t0 = time.perf_counter()
dispositivo = config.dispositivo()

checkpoint = mu.cargar_checkpoint(DIR_CORRIDA / "mejor.pt", dispositivo)
modelo = mu.modelo_del_checkpoint(checkpoint, dispositivo)
manifiesto_corrida = json.loads((DIR_CORRIDA / "manifest.json").read_text(encoding="utf-8"))

prueba = mu.cargar_split("test", DIR_PROCESSED, limite=N_MAX)
cargador = mu.crear_dataloader(prueba, TAM_BATCH, mezclar=False)

print(f"Modelo        : {checkpoint['experimento']}, epoch {checkpoint['epoch']}, "
      f"latente {checkpoint['dim_latente']}")
print(f"Entrenado con : torch {checkpoint['torch']} / torchvision {checkpoint['torchvision']}")
print(f"Validacion    : perdida b=1 = {checkpoint['perdida_val_beta1']:.2f}")
print(f"Prueba        : {len(prueba):,} skins, {len(cargador)} batches")
print(f"Dispositivo   : {dispositivo}")

# %% [markdown]
# ## 1. Reconstruccion y espacio latente
#
# La skin se reconstruye con `mu` y no con una muestra de la posterior: una
# reconstruccion tiene que ser reproducible. Eso es tambien lo que hizo el paso 3
# al validar --`CVAE.forward` usa `mu` cuando el modelo esta en `eval`--, asi que
# la perdida de abajo es **directamente comparable** con la de validacion.
#
# Dos escalas distintas, y conviene no confundirlas:
#
# - La **perdida** suma el error sobre los 4x64x64 valores de cada imagen, porque
#   asi `beta = 1` es el VAE estandar (ver `perdida_cvae`).
# - El **MSE por pixel** y el **MAE del alfa** promedian, que es lo interpretable:
#   la raiz del MSE en escala 0-255 dice cuantos niveles de color se equivoca en
#   promedio.

# %%
sumas = {"total": 0.0, "reconstruccion": 0.0, "kl": 0.0, "mse_rgb": 0.0, "mae_alfa": 0.0}
mus, kl_por_dim = [], []
vistas = 0

for x, c in cargador:
    x, c = x.to(dispositivo), c.to(dispositivo)
    with torch.no_grad():
        salida = modelo(x, c)
    rec = salida["rec"].float()
    p = mu.perdida_cvae(x, rec, salida["mu"], salida["logvar"], beta=1.0)
    n = x.shape[0]

    for clave in ("total", "reconstruccion", "kl"):
        sumas[clave] += p[clave].item() * n
    # Por pixel: el RGB y el alfa por separado, porque miden cosas distintas.
    sumas["mse_rgb"] += ((rec[:, :3] - x[:, :3]) ** 2).mean().item() * n
    sumas["mae_alfa"] += (rec[:, 3] - x[:, 3]).abs().mean().item() * n

    mus.append(salida["mu"].cpu())
    # KL de cada dimension, sin sumarla: es lo que dice cuanta informacion usa cada una.
    kl_d = -0.5 * (1.0 + salida["logvar"] - salida["mu"].pow(2) - salida["logvar"].exp())
    kl_por_dim.append(kl_d.float().cpu())
    vistas += n

mus = torch.cat(mus)
kl_por_dim = torch.cat(kl_por_dim).mean(dim=0)
varianza_mu = mus.var(dim=0, unbiased=True)
activas = int((varianza_mu > config.UMBRAL_UNIDAD_ACTIVA).sum())

reconstruccion = {
    "perdida_beta1": sumas["total"] / vistas,
    "reconstruccion": sumas["reconstruccion"] / vistas,
    "kl": sumas["kl"] / vistas,
    "mse_rgb_por_pixel": sumas["mse_rgb"] / vistas,
    "rmse_rgb_0_255": (sumas["mse_rgb"] / vistas) ** 0.5 * 255,
    "mae_alfa_0_255": sumas["mae_alfa"] / vistas * 255,
}
# "Unidades activas" con un umbral de 0.01 es una red de seguridad contra el
# colapso, no una medida de cuanto se usa el latente: una dimension puede pasar el
# umbral y aportar casi nada. Lo que lo cuenta de verdad es cuantas dimensiones
# concentran el KL, asi que se reporta las dos cosas.
kl_ordenado = kl_por_dim.sort(descending=True).values
acumulado = kl_ordenado.cumsum(0) / kl_ordenado.sum()
dims_para = {f"dims_{int(q * 100)}pct_kl": int((acumulado < q).sum()) + 1 for q in (0.5, 0.8, 0.9)}

latente = {
    "dimensiones": int(mus.shape[1]),
    "unidades_activas": activas,
    "umbral_unidad_activa": config.UMBRAL_UNIDAD_ACTIVA,
    "activas_umbral_0_1": int((varianza_mu > 0.1).sum()),
    "activas_umbral_0_5": int((varianza_mu > 0.5).sum()),
    "kl_por_dim_max": float(kl_por_dim.max()),
    "kl_por_dim_mediana": float(kl_por_dim.median()),
    "kl_por_dim_min": float(kl_por_dim.min()),
    "varianza_mu_min": float(varianza_mu.min()),
    "varianza_mu_mediana": float(varianza_mu.median()),
    **dims_para,
}

print(f"  perdida b=1 en prueba   {reconstruccion['perdida_beta1']:>10.2f}"
      f"   (validacion: {checkpoint['perdida_val_beta1']:.2f})")
print(f"    reconstruccion        {reconstruccion['reconstruccion']:>10.2f}")
print(f"    KL                    {reconstruccion['kl']:>10.2f}")
print(f"  MSE RGB por pixel       {reconstruccion['mse_rgb_por_pixel']:>10.5f}"
      f"   (RMSE {reconstruccion['rmse_rgb_0_255']:.1f} de 255)")
print(f"  MAE del alfa            {reconstruccion['mae_alfa_0_255']:>10.1f} de 255")
print(f"  unidades activas        {activas:>6} de {latente['dimensiones']}"
      f"   (varianza de mu > {config.UMBRAL_UNIDAD_ACTIVA})")
print(f"  KL por dimension        max {latente['kl_por_dim_max']:.3f}"
      f"   mediana {latente['kl_por_dim_mediana']:.3f}"
      f"   min {latente['kl_por_dim_min']:.3f}")
print(f"  varianza de mu          min {latente['varianza_mu_min']:.4f}"
      f"   mediana {latente['varianza_mu_mediana']:.4f}"
      f"   (activas con 0.1: {latente['activas_umbral_0_1']}"
      f", con 0.5: {latente['activas_umbral_0_5']})")
print(f"  el KL se concentra en   {latente['dims_50pct_kl']} dims el 50%"
      f", {latente['dims_80pct_kl']} el 80%, {latente['dims_90pct_kl']} el 90%")

# %% [markdown]
# ## 2. Fidelidad a la condicion `is_slim`
#
# Un VAE no clasifica, pero la condicion `is_slim` es binaria y se puede **medir**:
# se generan `N_MUESTRAS` skins desde `z ~ N(0, I)`, la mitad pidiendo classic y la
# mitad slim, con colores medios tomados de las skins de prueba; en lo generado se
# detecta el tipo de brazos con **la misma regla** del paso 2 y se compara con lo
# que se pidio.
#
# **Se mide sobre la salida cruda del decoder, no sobre la posprocesada.** Y es
# importante: `skin_utils.posprocesar(img, is_slim=True)` *fuerza* el bloque de la
# regla a transparente, asi que medir ahi daria aciertos del 100 % en la mitad slim
# por construccion, no porque el modelo haya aprendido nada. La salida cruda es la
# unica que responde la pregunta real. Igual se reporta la posprocesada abajo,
# porque es lo que termina viendo el usuario de la app, con esa aclaracion.

# %%
n_por_clase = N_MUESTRAS // 2
pedido = np.concatenate([np.zeros(n_por_clase, dtype=int), np.ones(n_por_clase, dtype=int)])

# Los colores salen de prueba y no de un uniforme: pedirle al modelo colores que
# el dataset nunca tuvo mediria extrapolacion, que es otra pregunta.
rng = np.random.default_rng(config.SEMILLA)
indices_color = rng.integers(0, len(prueba), size=len(pedido))
colores = prueba.condiciones[indices_color, 1:].numpy()
condiciones_pedidas = np.column_stack([pedido.astype(np.float32), colores]).astype(np.float32)

z = mu.muestrear_z(len(pedido), modelo.dim_latente, config.SEMILLA, dispositivo)

detectado_crudo, detectado_pos = [], []
color_crudo, color_pos = [], []
alfa_bloque = []  # para medir con cuanto margen se decide, no solo si acierta
BX0, BY0, BX1, BY1 = config.BLOQUE_SLIM

for inicio in range(0, len(pedido), TAM_BATCH):
    fin = min(inicio + TAM_BATCH, len(pedido))
    c = torch.from_numpy(condiciones_pedidas[inicio:fin])
    g = mu.generar(modelo, c, z=z[inicio:fin])
    # La regla pide que TODOS los pixeles del bloque esten bajo el umbral, asi que
    # el maximo del bloque es el valor que de verdad decide.
    alfa_bloque.append(g[:, 3, BY0:BY1, BX0:BX1].flatten(1).max(dim=1).values.cpu())

    for i, img in enumerate(mu.tensor_a_imagenes(g)):
        detectado_crudo.append(int(su.detectar_is_slim(img)))
        color_crudo.append(su.color_medio(img))
        p_img = su.posprocesar(img, is_slim=bool(pedido[inicio + i]))
        detectado_pos.append(int(su.detectar_is_slim(p_img)))
        color_pos.append(su.color_medio(p_img))

detectado_crudo = np.array(detectado_crudo)
detectado_pos = np.array(detectado_pos)
alfa_bloque = torch.cat(alfa_bloque).numpy()


def metricas_clasificacion(y_real, y_pred) -> dict:
    """Las cinco metricas que pide la consigna, sobre `is_slim`."""
    return {
        "accuracy": float(accuracy_score(y_real, y_pred)),
        "f1_macro": float(f1_score(y_real, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_real, y_pred)),
        "precision_macro": float(precision_score(y_real, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_real, y_pred, average="macro", zero_division=0)),
    }


fidelidad_slim = {
    "n_muestras": len(pedido),
    "crudo": metricas_clasificacion(pedido, detectado_crudo),
    "posprocesado": metricas_clasificacion(pedido, detectado_pos),
    "matriz_confusion_crudo": confusion_matrix(pedido, detectado_crudo, labels=[0, 1]).tolist(),
    "slim_pedidas_detectadas_slim": int(detectado_crudo[pedido == 1].sum()),
    "classic_pedidas_detectadas_slim": int(detectado_crudo[pedido == 0].sum()),
    # Con que margen se decide. Una accuracy perfecta pegada al umbral seria
    # fragil; lejos del umbral dice que el modelo aprendio la regla de verdad.
    "umbral_decision": config.UMBRAL_ALFA_SLIM,
    "alfa_max_del_bloque": {
        etiqueta: {
            "mediana": float(np.median(alfa_bloque[pedido == valor])),
            "p5": float(np.percentile(alfa_bloque[pedido == valor], 5)),
            "p95": float(np.percentile(alfa_bloque[pedido == valor], 95)),
        }
        for etiqueta, valor in (("pedido_classic", 0), ("pedido_slim", 1))
    },
}

print(f"  Sobre {len(pedido):,} skins generadas ({n_por_clase:,} classic + {n_por_clase:,} slim)\n")
print(f"  {'metrica':<18} {'crudo':>9} {'posproc.':>9}")
for clave in ("accuracy", "f1_macro", "mcc", "precision_macro", "recall_macro"):
    print(f"  {clave:<18} {fidelidad_slim['crudo'][clave]:>9.4f}"
          f" {fidelidad_slim['posprocesado'][clave]:>9.4f}")
mc = fidelidad_slim["matriz_confusion_crudo"]
print(f"\n  Matriz de confusion (crudo):  pedido classic -> {mc[0][0]:,} classic, {mc[0][1]:,} slim")
print(f"                                pedido slim    -> {mc[1][0]:,} classic, {mc[1][1]:,} slim")
print(f"\n  Margen de la decision (alfa maximo del bloque de la regla, umbral "
      f"{config.UMBRAL_ALFA_SLIM}):")
for etiqueta, datos in fidelidad_slim["alfa_max_del_bloque"].items():
    print(f"    {etiqueta:<16} mediana {datos['mediana']:.3f}"
          f"   p5 {datos['p5']:.3f}   p95 {datos['p95']:.3f}")

# %% [markdown]
# ## 3. Fidelidad del color medio
#
# Error absoluto medio, en escala 0-255, entre el color medio que se pidio y el que
# de verdad tiene la skin generada. El color se mide **ponderado por alfa**, con la
# misma funcion que calculo la condicion en el paso 2.

# %%
color_pedido = colores * 255.0
error_crudo = np.abs(np.array(color_crudo) * 255.0 - color_pedido)
error_pos = np.abs(np.array(color_pos) * 255.0 - color_pedido)

fidelidad_color = {
    "mae_0_255_crudo": float(error_crudo.mean()),
    "mae_0_255_posprocesado": float(error_pos.mean()),
    "mae_por_canal_crudo": {
        canal: float(error_crudo[:, i].mean()) for i, canal in enumerate("rgb")
    },
    "p90_0_255_crudo": float(np.percentile(error_crudo, 90)),
    "peor_0_255_crudo": float(error_crudo.max()),
}

print(f"  MAE del color medio     {fidelidad_color['mae_0_255_crudo']:>8.2f} de 255  (crudo)")
print(f"                          {fidelidad_color['mae_0_255_posprocesado']:>8.2f} de 255  (posprocesado)")
print("  por canal (crudo)       " + "  ".join(
    f"{canal} {v:5.2f}" for canal, v in fidelidad_color["mae_por_canal_crudo"].items()))
print(f"  percentil 90            {fidelidad_color['p90_0_255_crudo']:>8.2f}")
print(f"  peor caso               {fidelidad_color['peor_0_255_crudo']:>8.2f}")

# %% [markdown]
# ## Figuras
#
# Las cuatro van al disco --es lo que embebe el PDF de resumen-- y ademas se
# muestran inline, que es lo que hace util al PDF de evidencia (AGENTS.md,
# seccion 5). Las skins se aplanan sobre blanco y se amplian **sin suavizado**:
# interpolar pixel art lo arruina.

# %%
DIR_RESULTS.mkdir(parents=True, exist_ok=True)


def mostrar(eje, img, titulo=None):
    """Dibuja una skin en un eje, sin suavizado y sin ejes."""
    eje.imshow(su.componer_sobre(su.a_uint8(img)), interpolation="nearest")
    eje.set_xticks([])
    eje.set_yticks([])
    if titulo:
        eje.set_title(titulo, fontsize=7)


def guardar(fig, nombre):
    ruta = DIR_RESULTS / nombre
    fig.savefig(ruta, dpi=130, bbox_inches="tight")
    print(f"  {rel(ruta):<44} {ruta.stat().st_size / 1024:>7,.0f} KB")
    return ruta


# %% [markdown]
# ### Reconstrucciones: original arriba, reconstruccion abajo

# %%
n_rec = min(config.N_RECONSTRUCCIONES, len(prueba))
indices_rec = np.linspace(0, len(prueba) - 1, n_rec, dtype=int)
x_rec = torch.stack([prueba[i][0] for i in indices_rec]).to(dispositivo)
c_rec = torch.stack([prueba[i][1] for i in indices_rec]).to(dispositivo)
with torch.no_grad():
    rec_rec = modelo(x_rec, c_rec)["rec"]

fig, ejes = plt.subplots(2, n_rec, figsize=(1.35 * n_rec, 3.0))
for columna, (orig, recon) in enumerate(zip(
        mu.tensor_a_imagenes(x_rec.cpu()), mu.tensor_a_imagenes(rec_rec.cpu()))):
    slim = "slim" if su.detectar_is_slim(orig) else "classic"
    mostrar(ejes[0, columna], orig, slim)
    mostrar(ejes[1, columna], recon)
ejes[0, 0].set_ylabel("original", fontsize=8)
ejes[1, 0].set_ylabel("reconstruida", fontsize=8)
fig.suptitle(f"Reconstrucciones de prueba - {CORRIDA}", y=1.02)
fig.tight_layout()
guardar(fig, "reconstrucciones.png")
plt.show()

# %% [markdown]
# ### Muestras por condicion
#
# Dos filas por tipo de brazos, con colores medios fijos y variados: el latente es
# `z ~ N(0, I)` con la semilla de `config.py`, asi que la figura se repite igual en
# cualquier maquina.

# %%
COLORES_FIGURA = ["#6d524a", "#402f1f", "#7fb194", "#3b4b7a", "#b5651d", "#cfc9c2", "#2e2e2e"]
rgb_figura = np.stack([su.hex_a_rgb01(h) for h in COLORES_FIGURA])

fig, ejes = plt.subplots(2, len(COLORES_FIGURA), figsize=(1.35 * len(COLORES_FIGURA), 3.2))
for fila, is_slim in enumerate((0.0, 1.0)):
    c_fig = np.column_stack([np.full(len(rgb_figura), is_slim, dtype=np.float32), rgb_figura])
    z_fig = mu.muestrear_z(len(rgb_figura), modelo.dim_latente, config.SEMILLA + fila, dispositivo)
    g_fig = mu.generar(modelo, c_fig.astype(np.float32), z=z_fig)
    for columna, img in enumerate(mu.tensor_a_imagenes(g_fig.cpu())):
        mostrar(ejes[fila, columna], su.posprocesar(img, is_slim=bool(is_slim)),
                COLORES_FIGURA[columna] if fila == 0 else None)
    ejes[fila, 0].set_ylabel("slim" if is_slim else "classic", fontsize=8)
fig.suptitle(f"Generadas por condicion (posprocesadas) - {CORRIDA}", y=1.02)
fig.tight_layout()
guardar(fig, "muestras.png")
plt.show()

# %% [markdown]
# ### Interpolacion entre dos skins reales
#
# Se codifican dos skins de prueba --una classic y una slim, de colores distintos--
# y se interpola **el latente y la condicion a la vez**: si se interpolara solo `z`,
# el tipo de brazos y el color saltarian de golpe en el medio de la secuencia.

# %%
es_slim_prueba = prueba.condiciones[:, 0].numpy() > 0.5
i0 = int(np.flatnonzero(~es_slim_prueba)[0])
i1 = int(np.flatnonzero(es_slim_prueba)[0])
x01 = torch.stack([prueba[i0][0], prueba[i1][0]]).to(dispositivo)
c01 = torch.stack([prueba[i0][1], prueba[i1][1]]).to(dispositivo)
with torch.no_grad():
    mu01, _ = modelo.encoder(x01, c01)

pasos = mu.interpolar(modelo, mu01[0], c01[0], mu01[1], c01[1], config.N_PASOS_INTERPOLACION)
imagenes_pasos = mu.tensor_a_imagenes(pasos.cpu())

fig, ejes = plt.subplots(1, len(imagenes_pasos) + 2,
                         figsize=(1.25 * (len(imagenes_pasos) + 2), 1.9))
mostrar(ejes[0], mu.tensor_a_imagen(x01[0].cpu()), "origen\n(classic)")
for k, img in enumerate(imagenes_pasos):
    mostrar(ejes[k + 1], img, f"{k / (len(imagenes_pasos) - 1):.2f}")
mostrar(ejes[-1], mu.tensor_a_imagen(x01[1].cpu()), "destino\n(slim)")
fig.suptitle(f"Interpolacion de latente y condicion - {CORRIDA}", y=1.12)
fig.tight_layout()
guardar(fig, "interpolacion.png")
plt.show()

# %% [markdown]
# ### Matriz de confusion de `is_slim`

# %%
matriz = np.array(fidelidad_slim["matriz_confusion_crudo"])
fig, eje = plt.subplots(figsize=(3.6, 3.2))
eje.imshow(matriz, cmap="Blues")
for i in range(2):
    for j in range(2):
        eje.text(j, i, f"{matriz[i, j]:,}", ha="center", va="center",
                 color="white" if matriz[i, j] > matriz.max() / 2 else "black")
eje.set_xticks([0, 1], ["classic", "slim"])
eje.set_yticks([0, 1], ["classic", "slim"])
eje.set_xlabel("detectado en lo generado")
eje.set_ylabel("pedido")
eje.set_title(f"is_slim - accuracy {fidelidad_slim['crudo']['accuracy']:.3f}", fontsize=10)
fig.tight_layout()
guardar(fig, "matriz_confusion.png")
plt.show()

# %% [markdown]
# ## Metricas al disco

# %%
metricas = {
    "paso": "04_evaluate_model",
    "entorno": info_entorno,
    "corrida_evaluada": {
        "nombre": CORRIDA,
        "ruta": rel(DIR_CORRIDA),
        "experimento": checkpoint["experimento"],
        "epoch": checkpoint["epoch"],
        "dim_latente": checkpoint["dim_latente"],
        "beta_entrenamiento": checkpoint["beta"],
        "perdida_val_beta1": checkpoint["perdida_val_beta1"],
        "torch_entrenamiento": checkpoint["torch"],
        "torchvision_entrenamiento": checkpoint["torchvision"],
        "epochs_total": manifiesto_corrida.get("parametros", {}).get("epochs_total"),
    },
    "prueba": {"skins": len(prueba), "tam_batch": TAM_BATCH},
    "reconstruccion": reconstruccion,
    "latente": latente,
    "fidelidad_is_slim": fidelidad_slim,
    "fidelidad_color": fidelidad_color,
    "figuras": ["reconstrucciones.png", "muestras.png", "interpolacion.png",
                "matriz_confusion.png"],
    "minutos": round((time.perf_counter() - t0) / 60, 2),
}
(DIR_RESULTS / "metrics.json").write_text(
    json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"  {rel(DIR_RESULTS / 'metrics.json')}")

# %% [markdown]
# ## Verificaciones
#
# No alcanza con que el script termine: hay que comprobar que lo que se midio tiene
# sentido. Cada chequeo que falla se junta y se reporta al final, para ver todos los
# problemas de una vez y no solo el primero.

# %%
problemas = []

if reconstruccion["perdida_beta1"] > checkpoint["perdida_val_beta1"] * 1.25:
    problemas.append(
        f"la perdida de prueba ({reconstruccion['perdida_beta1']:.1f}) se aparta mas de 25% "
        f"de la de validacion ({checkpoint['perdida_val_beta1']:.1f}): revisar si las "
        f"particiones se mezclaron")
if activas == 0:
    problemas.append("ninguna unidad activa: el posterior colapso y el modelo no es generativo")
if reconstruccion["kl"] < 1.0:
    problemas.append(f"KL de prueba casi nulo ({reconstruccion['kl']:.3f}): colapso del posterior")
if len(pedido) != len(detectado_crudo):
    problemas.append("se pidieron y se midieron cantidades distintas de skins generadas")
if not np.isfinite(error_crudo).all():
    problemas.append("hay errores de color no finitos: alguna skin generada salio vacia")

print(f"  perdida de prueba vs validacion   {reconstruccion['perdida_beta1']:.2f} vs "
      f"{checkpoint['perdida_val_beta1']:.2f}  "
      f"({100 * (reconstruccion['perdida_beta1'] / checkpoint['perdida_val_beta1'] - 1):+.1f} %)")
print(f"  unidades activas                  {activas} de {latente['dimensiones']}")
print(f"  skins generadas y medidas         {len(detectado_crudo):,}")
print(f"  errores de color finitos          {bool(np.isfinite(error_crudo).all())}")

if problemas:
    print("\nPROBLEMAS:")
    for p in problemas:
        print(f"  - {p}")
    raise SystemExit(1)
print("\nTodas las verificaciones pasaron.")

# %% [markdown]
# ## Resumen

# %%
print("=" * 72)
print(f"  Paso 4 terminado - {CORRIDA}")
print("=" * 72)
print(f"  Prueba                  : {len(prueba):,} skins")
print(f"  Perdida b=1             : {reconstruccion['perdida_beta1']:.2f}"
      f"  (validacion {checkpoint['perdida_val_beta1']:.2f})")
print(f"  RMSE del RGB            : {reconstruccion['rmse_rgb_0_255']:.1f} de 255")
print(f"  MAE del alfa            : {reconstruccion['mae_alfa_0_255']:.1f} de 255")
print(f"  Unidades activas        : {activas} de {latente['dimensiones']}")
print(f"  is_slim accuracy        : {fidelidad_slim['crudo']['accuracy']:.4f}"
      f"   F1 macro {fidelidad_slim['crudo']['f1_macro']:.4f}"
      f"   MCC {fidelidad_slim['crudo']['mcc']:.4f}")
print(f"  MAE del color medio     : {fidelidad_color['mae_0_255_crudo']:.2f} de 255")
print(f"  Salida                  : {rel(DIR_RESULTS)}")
print(f"  Duracion                : {metricas['minutos']} min")
