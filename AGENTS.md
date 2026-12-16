# AGENTS.md — Guía y restricciones del proyecto

Andamiaje para cualquier persona que clone este repo o para un agente que vaya a modificarlo.
Leer antes de tocar código. El [README](README.md) explica **qué** es el proyecto; este archivo
explica **cómo se trabaja sobre él** y **qué no hay que romper**.

---

## 1. Contexto académico

Trabajo Práctico Integrador de **Redes Neuronales Profundas**, Ingeniería en Sistemas de Información,
UTN Facultad Regional Mendoza. El componente inteligente es un **generador de skins de Minecraft**
basado en un **autoencoder variacional condicional (CVAE)**: el encoder es una **ResNet18
preentrenada en ImageNet y ajustada (*fine-tuning*)**, el decoder es propio, y la condición es el
tipo de brazos (classic o slim) más el color medio de la skin. Se entrena sobre un subconjunto del
dataset público `javi22/minecraft-skins`.

Lo que la cátedra exige y condiciona el código: **fine-tuning de un modelo preentrenado** (no usarlo
tal cual), entrenamiento en **PyTorch**, dataset público, interfaz en **Streamlit** desplegada en
hosting gratuito, estructura `data/` + `dev/` + `prod/` con `prod/` autocontenido, y notebooks que
documenten dataset, entrenamiento y evaluación.

> **[`docs/plan-proyecto.md`](docs/plan-proyecto.md)** tiene el resto: la tabla completa de
> requisitos con su estado, el mapa entre las etapas de la cátedra y los pasos del pipeline, y el plan
> de cada etapa. **Leerlo antes de planificar una entrega** o de discutir si algo cumple con lo
> pedido. Las fechas del PDF de la consigna son de 2025 y no son las de esta cursada.

---

## 2. Mapa del repo

```
dev/        FUENTE DE VERDAD. Los 5 pasos del pipeline, cada uno un script .py en formato
            percent (01_download_and_extract.py ... 05_export_model.py), más los módulos
            compartidos sin número (config.py, skin_utils.py, model_utils.py).
notebooks/  Un notebook (.ipynb) por cada script de dev/, GENERADO con jupytext y guardado
            en el repo LIMPIO (sin outputs). Es lo que se abre en Colab. Nunca se edita a mano.
prod/       App Streamlit desplegable. Es lo único que necesita el deploy.
docs/       Documentación del proyecto: plan-proyecto.md, un PDF de resumen y uno de evidencia
            por paso, el documento general vivo y el generador que los imprime (ver la
            sección 6). Guarda también la consigna, que no se versiona.
data/       Todo lo que genera el pipeline: crudos, skins extraídas, tensores de
            entrenamiento / validación / prueba, checkpoints y resultados.
            NO se versiona (ver la sección 3).
```

> La consigna ubica los notebooks de desarrollo dentro de `dev/` (por ejemplo `model_dev.ipynb`).
> Acá `dev/` guarda el código fuente y los notebooks viven en `notebooks/`, generados desde ahí. Las
> carpetas que la consigna no pide son `notebooks/` y `docs/`: aclararlo en el README.

Estructura interna de `data/` (la crean los scripts, no se arma a mano):

```
data/
├── raw/            Un shard parquet de Hugging Face (≈ 400 MB), tal como se descargó
├── skins/          PNG 64x64 RGBA: skins/<split>/<id>.png + manifest.csv
├── processed/      Tensores listos para entrenar: train.pt, val.pt, test.pt + manifest.json
├── checkpoints/    Pesos y curvas de cada corrida de entrenamiento
└── results/        Métricas, grillas de muestras y reportes del paso 4
```

---

## 3. Stack y decisiones técnicas

| Aspecto | Decisión |
|---|---|
| **Dataset** | **[`javi22/minecraft-skins`](https://huggingface.co/datasets/javi22/minecraft-skins)** en Hugging Face: 19.973.824 skins en **80 archivos parquet de 250.000 filas** (32,2 GB en total), con las columnas `id`, `image` (bytes PNG RGBA), `width`, `height` y `type`. Se usan solo las de `type == "64x64"` (formato moderno, 17.001.398 filas). **Se baja un único shard** (≈ 400 MB) y de ahí se toma la muestra |
| **Muestra** | **30.000 skins únicas** (deduplicadas por SHA-256 de los píxeles), con split **80 / 10 / 10 decidido por el hash** de cada skin |
| **Modelo a ajustar** | **ResNet18** de `torchvision.models` con pesos `IMAGENET1K_V1`, usada como **encoder** del CVAE (≈ 11,2 M de parámetros sin la capa `fc`). Se adapta `conv1` a 4 canales (RGBA). El decoder es propio: convoluciones transpuestas |
| **Condición** | `c = [is_slim, mean_r, mean_g, mean_b]`: tipo de brazos (0 = classic, 1 = slim) y color medio ponderado por alfa, en 0–1. Se calcula solo desde la imagen: no hay etiquetas externas |
| **Espacio latente** | 128 dimensiones por defecto (parámetro de `config.py`) |
| **Framework** | **PyTorch + torchvision**. En el entorno local de desarrollo: `torch==2.5.1+cpu` y `torchvision==0.20.1+cpu` —alcanza, porque los pasos 1, 2, 4 y 5 no usan GPU—. En Colab **no se instalan**: se usa el que trae el runtime |
| **App** | **Streamlit 1.68.0** (la última, confirmada con `pip index versions streamlit` el 3-dic-2026; **antes de bumpearla, volver a confirmarla** y usar la misma en `dev/` y `prod/`). Streamlit ya no soporta Python 3.10 desde la 1.66: usar **Python 3.11 o 3.12** y elegir esa misma versión al desplegar |
| **Imágenes** | `Pillow` + `numpy` para decodificar los PNG y armar los tensores |
| **Descarga** | `huggingface_hub` + `pyarrow`. Se evita `datasets`: no hace falta para leer un parquet y es una dependencia menos |
| **Métricas** | `scikit-learn` (Accuracy, **macro F1**, **MCC**, precision y recall) aplicadas a la **fidelidad de la condición `is_slim`** en las skins generadas, más las métricas propias de un VAE: error de reconstrucción, KL, unidades activas y error del color medio (ver el paso 4) |
| **Entrenamiento** | **Google Colab con CUDA** |
| **Notebooks** | `jupytext` (script → notebook), `jupyter` + `nbconvert` (exportar), `nbstripout` (no commitear outputs), `ipykernel` |
| **Documentación** | HTML + CSS impreso a PDF con el Chrome o el Edge del sistema en modo headless, vía `docs/generar_pdf.py`. Sin pandoc, sin LaTeX, sin instalar nada |

Notas sobre las decisiones:

- **Por qué un CVAE con encoder preentrenado.** Un VAE entrenado desde cero no cumple la letra de la
  consigna (que pide, como mínimo, fine-tuning). Con la ResNet18 como encoder sí, y el costo extra es
  casi nulo. El experimento E0 (encoder sin preentrenar) sirve de *baseline* para mostrar qué aporta
  el preentrenamiento.
- **Por qué un shard y no `streaming=True`.** Un archivo bajado por nombre y fijado a una `revision`
  es reproducible y se puede volver a leer sin red; el streaming depende del orden y de la
  conectividad. Cada shard trae 250.000 filas, de sobra para sacar 30.000 skins únicas.
- **Por qué el split sale del hash.** El dataset no trae partición. Asignar el split por
  `int(sha256[:8], 16) % 100` es determinístico, no depende del orden de las filas ni de una semilla, y
  manda siempre la misma skin a la misma partición. **Limitación a declarar:** elimina duplicados
  exactos, no skins casi idénticas (la misma con un retoque), que pueden caer en particiones distintas.
- **Por qué `conv1` de 4 canales.** Las skins son RGBA y la transparencia es información (qué partes
  del atlas se usan). Se copian los filtros preentrenados de RGB y el canal alfa se inicializa con el
  promedio de esos filtros. Además, antes de entrenar se **canonicaliza** la imagen: donde alfa es 0,
  el RGB se pone en 0, porque ahí el color es basura que no debe aprender el modelo.
- **Por qué se quita el `maxpool` del encoder.** Con entradas de 64x64 el stem de ResNet reduce
  demasiado rápido y el pixel art pierde detalle. Sin `maxpool` el mapa final es de 4x4x512. Es un
  parámetro de `config.py` (`QUITAR_MAXPOOL`): si se cambia, documentarlo.
- **Por qué no hay data augmentation.** Un espejado o una rotación del atlas **no produce una skin
  válida**: cada región del atlas tiene un significado fijo (cabeza, torso, brazo derecho...).
- **Por qué las métricas de clasificación se aplican a `is_slim`.** Un VAE no clasifica, pero la
  condición `is_slim` es binaria y se puede **medir**: se generan skins pidiendo classic o slim, se
  detecta el tipo de brazos en lo generado con la misma regla de siempre y se comparan ambos. Eso
  mide si el modelo respeta la condición. La calidad de la reconstrucción y del espacio latente se
  mide con las demás métricas.
- **Por qué la versión de Streamlit se pinea.** El comando de instalación de `prod/requirements.txt`
  debe dar el mismo resultado hoy y el día de la defensa.
- **Versión de PyTorch.** El paso 3 guarda `torch.__version__` y `torchvision.__version__` dentro del
  checkpoint, y **ese es el pin autoritativo**: `prod/requirements.txt` tiene que pinear la versión que
  guardó el modelo (la de Colab), no la del entorno local. Hasta que exista el primer checkpoint, el
  pin de `prod/` es provisorio y queda marcado como tal en el archivo.
- **Los pines exactos del resto** (`pillow`, `pyarrow`, `scikit-learn`, etc.) salen de un `pip freeze`
  del entorno donde el pipeline corrió bien, y se escriben en `dev/requirements.txt` y
  `prod/requirements.txt`.

> **Verificado el 3-dic-2026** contra la API de Hugging Face, y a reconfirmar si el paso 1 falla:
> el repo se lee **sin iniciar sesión** (no está `gated` ni privado, no devuelve `401` como pasó con
> `confit/gtzan` en otro proyecto), la `revision` es
> `19cea14de97db2af4a72241d08c70823340dd525`, y los 80 parquets se llaman
> `data/skins-00000.parquet` hasta `data/skins-00079.parquet`.
>
> **Queda a verificar al implementar el paso 1**, y anotar el resultado en el manifiesto: la regla de
> detección de `is_slim` (ver el paso 2), revisándola a ojo sobre unas 20 skins. Necesita skins en
> disco, así que no se pudo cerrar en la etapa 1.

### Restricción: `data/` no se versiona

La licencia del dataset figura como `other` y remite a la del dataset fuente
(`nyuuzyou/Minecraft-Skins-20M`), con fines de investigación y educación; las skins son contenido
creado por jugadores. Además el shard pesa ≈ 400 MB y se regenera completo con el paso 1. Por eso
**nada de `data/` entra al repo**. `.gitignore` excluye:

```
data/
*.parquet   *.pt
docs/corridas/*.html
docs/Trabajo Práctico Integrador*.pdf
```

El HTML de `docs/corridas/` es un intermedio generado y pesado: al repo entra solo su PDF.

**Reglas:**

- No commitear skins, parquets, tensores ni checkpoints.
- Tampoco material de la cátedra (la consigna en PDF): se usa en local, no se republica.
- No subir el subset a un release, a un drive público ni a Hugging Face.
- Si hace falta mostrar muestras (informe, presentación, README), usar **grillas de skins generadas
  por el modelo y capturas de la app**, no volcados del dataset.
- Los únicos binarios que entran al repo son el **modelo entrenado** (`prod/modelo.pth`) y los **PDF
  de `docs/`**. `modelo.pth` debe pesar menos de 100 MB (límite de GitHub): con ResNet18 más el
  decoder debería quedar en unas decenas de MB; si superara los 80 MB, exportar los pesos en
  `float16`, y si aun así no entra, pasarlo a Git LFS.

---

## 4. Pipeline de reproducción

Orden estricto: cada paso consume lo que produjo el anterior. Cada paso es un script y se corre
**desde `dev/`**:

```bash
cd dev
pip install -r requirements.txt          # Python 3.11 o 3.12
python 01_download_and_extract.py
```

El criterio de éxito es el código de salida. Los parámetros se pasan por **variable de entorno**
(`SHARD`, `N_SKINS`, `REVISION`, `EXPERIMENTO`, `BETA`, `LATENT_DIM`, `SMOKE`), no por `argparse`, para
que el mismo archivo corra igual como script y como notebook (ver la sección 5). Todos tienen un
default en `config.py`.

| Paso | Script (en `dev/`) | Consume | Produce |
|---|---|---|---|
| 1 | `01_download_and_extract.py` | repo `javi22/minecraft-skins` en Hugging Face | `data/raw/` y `data/skins/` |
| 2 | `02_preprocess_and_dataset.py` | `data/skins/` | `data/processed/` |
| 3 | `03_train.py` (`EXPERIMENTO=finetune`) | `data/processed/` | `data/checkpoints/` |
| 4 | `04_evaluate_model.py` | `data/checkpoints/` y `data/processed/` | `data/results/` |
| 5 | `05_export_model.py` | `data/checkpoints/` | `prod/modelo.pth` |

### Reproducibilidad

El pipeline tiene que dar el mismo resultado en cualquier máquina. Para eso:

- **Semillas fijas** (`random`, `numpy`, `torch` y `torch.cuda`) desde `config.py`, y
  `torch.backends.cudnn.deterministic = True` en el paso 3. Aun así, en GPU puede quedar una
  variación mínima entre corridas: documentarla, no esconderla.
- **Dataset fijado a una revisión.** El paso 1 registra en el manifiesto el *commit* (`revision`) del
  repo de Hugging Face que descargó, junto con el nombre del shard, y acepta `REVISION=<commit>` y
  `SHARD=<n>` para volver a esa misma versión.
- **Cada paso escribe un `manifest.json`** con parámetros, versiones de las librerías, cantidades y
  semilla, para poder reconstruir cómo se generó cada artefacto.
- **Los scripts nunca pisan un destino.** Si la carpeta de salida ya existe, abortan. Para rehacerla,
  borrarla o pasar otra ruta de salida.
- **Todos los parámetros viven en `dev/config.py`.** Los defaults de este archivo son un punto de
  partida: si se cambia uno, se documenta en la celda de parámetros, en el manifiesto y en el PDF de
  resumen del paso.

### Paso 1 — `01_download_and_extract.py`

- Lista los archivos del repo con `huggingface_hub`, elige el parquet número `SHARD` (por defecto el
  primero, en orden alfabético) y lo baja a `data/raw/` con `hf_hub_download`. Registra la `revision`.
- Lee el parquet con `pyarrow` por lotes, **se queda solo con `type == "64x64"`** y decodifica cada PNG
  con `Pillow` a RGBA de 8 bits.
- **Canonicaliza** (RGB = 0 donde alfa = 0), descarta las skins totalmente transparentes y
  **deduplica por SHA-256** de los bytes canonicalizados.
- **Muestrea** `N_SKINS` skins (por defecto 30.000) con la semilla de `config.py`.
- **Asigna el split** por hash: `int(sha256[:8], 16) % 100` → `< 80` train, `< 90` validación, resto
  prueba.
- Escribe cada skin como PNG en `data/skins/<split>/<id>.png` y `data/skins/manifest.csv` con
  `id, sha256, split`.
- **Valida** al terminar: todas son 64x64 RGBA, no hay hashes repetidos, y los tamaños de los tres
  splits están cerca del 80 / 10 / 10 (con 30.000 skins, ≈ 24.000 / 3.000 / 3.000). Si el shard no
  alcanza para `N_SKINS` skins únicas, falla con un mensaje claro.
- Si `data/skins/` ya existe, aborta. Si `data/raw/` ya existe, saltea la descarga y solo extrae.

### Paso 2 — `02_preprocess_and_dataset.py`

Convierte las skins en tensores y calcula la condición de cada una. **El split ya viene hecho** (paso
1): no se re-splitea.

| Atributo de la condición | Cómo se calcula |
|---|---|
| `is_slim` | Brazos de 3 px. Regla: es *slim* si el bloque `x ∈ {54, 55}`, `y ∈ [20, 31]` del atlas (la parte que una skin con brazos finos no usa) tiene **todos sus píxeles por debajo del umbral de alfa** (`UMBRAL_ALFA_SLIM = 0,5` en escala 0–1). Con las skins reales el alfa es 0 o 255, así que equivale a «alfa = 0»; el umbral existe para que el paso 4 y la app midan lo generado —donde el alfa es continuo— con la **misma** función. **Verificarla a ojo** sobre unas 20 skins antes de fiarse |
| `mean_r`, `mean_g`, `mean_b` | Color medio de toda la imagen **ponderado por alfa**, dividido por 255 para quedar en 0–1 |

El paso 2 deja en `data/processed/` un archivo por split (`train.pt`, `val.pt`, `test.pt`) y un
`manifest.json`. Cada archivo es un diccionario con `imagenes` de forma `(N, 4, 64, 64)` en `uint8`,
`condiciones` de forma `(N, 4)` en `float32` —`[is_slim, mean_r, mean_g, mean_b]`—, los `ids` y los
nombres de los campos. El manifiesto guarda además la proporción de skins *slim* por split y el
histograma del color medio.

Son tensores y **no** objetos `Dataset` pickleados: `torch.load` usa `weights_only=True` por defecto y
un objeto arbitrario no carga sin bajar esa guarda. La función `cargar_split()` los lee y devuelve el
`Dataset` armado (convierte a `float32` en 0–1). Vive en `model_utils.py` y no en el script del paso 2,
porque los pasos 3 y 4 también la necesitan y **un módulo que empieza con un número no es
importable**.

**No hay data augmentation** (ver la sección 3). **Respetar el split que sale del hash:** no mezclar
particiones.

### Paso 3 — `03_train.py`

**El modelo** (`model_utils.py`):

- **Encoder:** ResNet18 con `conv1` de 4 canales y sin `maxpool`. Normaliza el RGB con la media y el
  desvío de ImageNet (dentro del modelo, como *buffers*) y deja el alfa en 0–1. La salida del pooling
  global (512) se concatena con la condición `c` y alimenta dos capas lineales: `mu` y `logvar`
  (acotado a `[-10, 10]` por estabilidad).
- **Reparametrización:** `z = mu + exp(0.5 · logvar) · eps`.
- **Decoder:** `[z, c]` → capa lineal a `512 × 4 × 4` → 4 bloques `ConvTranspose2d` (4→8→16→32→64
  píxeles, con BatchNorm y ReLU) → convolución de 4 canales → `sigmoid`.
- **Pérdida:** reconstrucción (MSE sumado por imagen) + `β · KL`, con **calentamiento lineal de `β`**
  desde 0 durante los primeros epochs para evitar el colapso del posterior.

**Los experimentos** (variable `EXPERIMENTO`):

| `EXPERIMENTO` | Encoder | Entrenamiento |
|---|---|---|
| `scratch` (E0) | ResNet18 con `weights=None` | Completo, un solo learning rate |
| `frozen` (E1) | Preentrenado | Solo fase 1: encoder congelado, se entrenan cabezas y decoder |
| `finetune` (E2) | Preentrenado | Fase 1 + **fase 2**: se descongela todo con learning rate más bajo |

Reglas:

- El encoder se crea con `weights=IMAGENET1K_V1` (descarga los pesos de `download.pytorch.org`; en
  Colab funciona). Con el encoder congelado, las capas BatchNorm van en modo `eval`.
- **El paso 3 nunca toca el conjunto de prueba.** Elige el mejor checkpoint por la **pérdida de
  validación calculada con `β = 1`** (reconstrucción + KL), con el mismo criterio en todos los
  experimentos para que sean comparables, aunque se entrene con otro `β`. Desempate por el MSE de
  reconstrucción.
- Usa CUDA si está disponible, con `torch.autocast` (precisión mixta) pero **calculando la pérdida en
  `float32`**. Imprime al inicio el dispositivo y las versiones.
- Guarda en `data/checkpoints/<corrida>/`: el mejor checkpoint, `history.json` (curvas de pérdida,
  reconstrucción y KL por epoch) y el `manifest.json` de la corrida.
- **Acepta `SMOKE=1`**: un epoch, un subconjunto chico, sin CUDA y sin escribir checkpoint. Es la
  prueba de humo que deja verificar el paso en CPU en menos de un minuto, y hace falta porque es el
  único paso que ningún agente puede correr de verdad (ver la sección 5).

### Paso 4 — `04_evaluate_model.py`

Único lugar donde se evalúa sobre **prueba**, y una sola vez por modelo candidato final. Tres grupos
de métricas:

**1. Reconstrucción y espacio latente** (sobre las skins de prueba):

| Métrica | Qué mide |
|---|---|
| MSE de reconstrucción | Error promedio por píxel en RGB, y MAE del canal alfa |
| Pérdida con `β = 1` | Reconstrucción + KL, comparable con la de validación |
| KL por dimensión | Cuánta información usa cada dimensión del latente |
| Unidades activas | Dimensiones con varianza de `mu` mayor a 0,01 entre las skins: detecta el colapso del posterior |

**2. Fidelidad a la condición `is_slim`** (métricas de clasificación). Se generan unas 2.000 skins con
`z ~ N(0, I)`, la mitad pidiendo *classic* y la mitad *slim*, con colores medios tomados de las skins
de prueba. En lo generado se detecta el tipo de brazos con la misma regla del paso 2 (alfa menor a
0,5 en el bloque) y se compara con lo pedido:

| Métrica | Cómo se calcula |
|---|---|
| Accuracy | `accuracy_score` |
| Macro F1 | `f1_score(average="macro")` |
| MCC | `matthews_corrcoef` |
| Precision | `precision_score(average="macro")` |
| Recall | `recall_score(average="macro")` |

**3. Fidelidad del color:** error absoluto medio (en escala 0–255) entre el color medio pedido y el
medido en la skin generada.

Además produce en `data/results/`: `metrics.json`, la matriz de confusión de `is_slim` (PNG) y tres
figuras para el informe y la presentación: **reconstrucciones** (original arriba, reconstrucción
abajo), **muestras** por condición (classic y slim, con varios colores) e **interpolación** entre dos
skins.

### Paso 5 — `05_export_model.py`

Exporta el mejor checkpoint a **`prod/modelo.pth`**, un único archivo con un diccionario de tipos
simples (carga con `weights_only=True`):

```
state_dict (encoder + decoder), arquitectura, dimensión del latente, nombres de la
condición, parámetros de preprocesamiento (regla de is_slim, umbral de alfa), métricas
finales, versiones de torch y torchvision
```

Tiene que cerrar con una **prueba de humo**: cargar `modelo.pth` en CPU, reconstruir una skin y
generar una desde ruido, y comprobar que el modelo y el preprocesamiento de `prod/utils.py` dan el
mismo resultado (dentro de una tolerancia) que `dev/model_utils.py` y `dev/skin_utils.py`. También
verifica que el archivo pese menos de 100 MB.

---

## 5. Flujo de trabajo

**Se trabaja solo sobre `main`.** No hay ramas de feature ni pull requests: para un TP con un grupo
chico, el control de ramas es ceremonia que no paga. Lo que sí importa:

- **`git pull --rebase` antes de pushear.** Varias personas sobre la misma rama chocan seguido; con
  rebase el historial queda lineal en vez de lleno de merges automáticos.
- **El reparto de carpetas es estricto.** Todo el pipeline, de la descarga a la exportación del
  modelo, vive en `dev/`. En `prod/` solo va lo necesario para desplegar la app de Streamlit. Nada de
  entrenar, evaluar o preprocesar desde `prod/`.
- **El modelo exportado es el único puente `dev/` → `prod/`.** Re-exportarlo solo justo antes de
  desplegar, no en cada corrida de entrenamiento: si dos personas exportan a la vez sobre `main`, el
  conflicto es feo de resolver.

### Los scripts son la fuente de verdad

**La fuente de verdad vive en `dev/`, y es el `.py`. Se edita el script. El notebook se genera a
partir del script, nunca al revés.** Un `.ipynb` es JSON con metadata por celda: con todo el grupo
pusheando a `main` sin PRs, sus conflictos son de los que se resuelven descartando trabajo. El `.py`
diffea limpio y el pipeline se corre encadenado.

**Regla general: cada script de pipeline que se escribe en `dev/` tiene su `.ipynb` en `notebooks/`,
con el mismo nombre.**

| Script | Notebook |
|---|---|
| `dev/01_download_and_extract.py` | `notebooks/01_download_and_extract.ipynb` |
| `dev/02_preprocess_and_dataset.py` | `notebooks/02_preprocess_and_dataset.ipynb` |
| `dev/03_train.py` | `notebooks/03_train.ipynb` |
| `dev/04_evaluate_model.py` | `notebooks/04_evaluate_model.ipynb` |
| `dev/05_export_model.py` | `notebooks/05_export_model.ipynb` |

Los módulos compartidos (`config.py`, `skin_utils.py`, `model_utils.py`) son **librerías**, no scripts
de pipeline: no llevan notebook. Viven sin prefijo numérico porque **un módulo que empieza con un
número no es importable en Python**. Todo lo que comparten los pasos va ahí, no duplicado.

Para que el notebook generado tenga celdas con sentido y no un bloque único, los scripts se escriben
con separadores de celda del formato *percent*. **El archivo arranca con un `# %%` antes del
docstring**: sin ese marcador, la vuelta `.ipynb → .py` se lo agrega sola y te deja un diff espurio.

```python
# %%
"""
Paso N — qué hace.
"""

# %% [markdown]
# ## Carga de los tensores
# Breve explicación de lo que hace el bloque.

# %%
import torch
...
```

**Los notebooks se commitean siempre limpios, sin outputs, y siempre al día con su script.** Un
notebook que quedó atrasado respecto del `.py` es un bug, no un estado válido: Colab abre el notebook
del repo, así que si está viejo corre código viejo. Regenerarlo antes de commitear cualquier cambio en
un script:

```bash
cd dev
jupytext --to notebook -k skins-cvae --output ../notebooks/03_train.ipynb 03_train.py
# los cinco de una vez:
for f in 0*.py; do jupytext --to notebook -k skins-cvae --output ../notebooks/${f%.py}.ipynb $f; done
```

Y para no subir outputs sin querer, instalar el filtro una vez por clon:

```bash
nbstripout --install --attributes .gitattributes
```

El filtro actúa al hacer `git add`, así que **el archivo en disco conserva sus outputs** y lo que se
guarda limpio es la copia de git. De eso depende la secuencia de la sección 6: se ejecuta, se exporta
la evidencia desde el archivo con outputs, y recién al final se limpian.

Si editaste algo en el notebook (pasa, sobre todo en Colab), hay que volcarlo al script antes de
commitear: `jupytext --to py:percent --output dev/03_train.py notebooks/03_train.ipynb`, revisando el
diff, y volver a generar el notebook.

Cuatro convenciones, para que el mismo archivo corra como script, en local como notebook y en Colab, y
para que sirva de entregable. Las cuatro son **celdas del `.py`**:

- **Celda 1, arranque:** bloque idempotente que deja el directorio de trabajo en `dev/` en los tres
  casos: si detecta Colab, clona el repo, se ubica en `dev/` e instala lo que falte; si el notebook
  corre desde `notebooks/` en local, sube a `../dev`; y como script no hace nada. Es requisito:
  la corrida de entrega es en Colab y es de punta a punta (ver más abajo).

```python
# %%
import os, sys
from pathlib import Path

if "google.colab" in sys.modules and not Path("config.py").exists():
    os.system("git clone <URL-del-repo> repo")
    os.chdir("repo/dev")
    os.system("pip install -q pillow pyarrow huggingface_hub scikit-learn")
elif Path("../dev/config.py").exists() and not Path("config.py").exists():
    os.chdir("../dev")          # notebook corrido desde notebooks/
```

- **Celda 2, entorno:** `config.imprimir_entorno()`, que imprime fecha y hora, dispositivo, versiones
  de `torch`, `torchvision` y `pillow`, la semilla y la `revision` del dataset. Ese output es la
  primera página del PDF de evidencia y es lo que identifica a qué corrida corresponde cada
  documento.
- **Celda 3, parámetros:** `os.environ.get("NOMBRE", config.DEFECTO)` para cada parámetro que se
  quiera poder cambiar sin editar el archivo. **No se usa `argparse`:** un notebook ejecutado no recibe
  argumentos de línea de comandos. En local se pasa como variable de entorno (`BETA=0.5 python
  03_train.py`) y en Colab se edita la celda.
- **Figuras:** `plt.savefig()` al PNG en `data/results/` **y además** `plt.show()`. El archivo es lo
  que embebe el PDF de resumen; la figura inline es lo que hace útil al PDF de evidencia.

### Cómo se ejecutan los pasos

Preparación, **una vez por máquina** (el kernel no viene registrado y sin él la ejecución del notebook
falla):

```bash
pip install -r dev/requirements.txt
python -m ipykernel install --user --name skins-cvae --display-name "skins-minecraft-cvae"
nbstripout --install --attributes .gitattributes
```

**Para desarrollar y depurar se corre el script** (`python 02_preprocess_and_dataset.py`, desde
`dev/`): no pasa por Jupyter, es rápido y el código de salida alcanza. Los pasos que corren en CPU (1,
2, 4 y 5) los ejecuta un agente solo, sin intervención.

**El criterio de éxito es el código de salida, no la inspección de los outputs.** Si el script
termina con 0, el paso corrió completo. Si da distinto de cero, el traceback sale por `stderr`. En
Windows, ejecutar notebooks escupe además un warning de `zmq` sobre el event loop y otro sobre TCP sin
cifrar: son ruido del kernel local, no fallas.

**Al cerrar un paso se ejecuta su notebook** para que la corrida deje outputs y se pueda exportar la
evidencia (ver la secuencia de la sección 6). Como los scripts no pisan un destino, **hay que borrar
antes la salida del paso** que dejaron las corridas de prueba.

**No abrir el notebook ejecutado para verificarlo.** Un notebook con figuras pesa decenas de miles de
tokens en base64: leerlo —o peor, `cat`earlo— es el gasto más caro y más evitable de todo el flujo.
Lo que haya que ver se imprime con `print` y sale por `stdout`. Para depurar, con los outputs de
texto alcanza:

```bash
jq -r '.cells[] | select(.outputs) | .outputs[] | (.text? // .data["text/plain"]? // empty)' \
   notebooks/02_preprocess_and_dataset.ipynb | tail -60
```

**El paso 3 no lo corre ningún agente**: necesita GPU, o sea Colab, que pide sesión de navegador y
login de Google. Para que igual sea verificable sin GPU acepta `SMOKE=1` (ver la sección 4).

### La corrida de entrega se hace en Colab, de punta a punta

El repo transporta **código**, no corridas: los scripts son la fuente, los notebooks viajan limpios y
los checkpoints no entran. La ejecución que se le entrega a la cátedra la hace una persona en Colab,
corriendo los cinco notebooks en orden en la misma sesión, y vive **fuera del repo**: los `.ipynb`
ejecutados se bajan (*File > Download .ipynb*) y se guardan en la carpeta de Drive del grupo,
nombrados por entrega y fecha.

Eso implica que los cinco notebooks tienen que ser ejecutables en Colab, no solo el paso 3:

- La celda de arranque idempotente es obligatoria en todos.
- Ninguna ruta puede asumir que estás en local, y nada puede depender de Chrome headless, que en
  Colab no existe: **los PDFs se generan siempre en una máquina local**, nunca desde un notebook.
- Los pasos 1 y 2 corren en el runtime: ≈ 400 MB de descarga más el armado de los tensores. Conviene
  hacer la corrida de una sentada, o montar Drive y persistir `data/processed/` para no volver a
  bajar todo.
- La evidencia del paso 3 sale de esa corrida: en Colab se exporta con
  `jupyter nbconvert --to html --no-prompt`, se baja el HTML y se imprime en local.

> **Cadencia de entrega:** no hay entrega semanal fija. Se avanza y se entrega **por etapa
> terminada**, y el vehículo es este repositorio público más el PDF de resumen de la etapa. Si en
> algún momento la cátedra pide el archivo en vez del link, se baja de Colab el `.ipynb` ejecutado.

### Entrenamiento en Google Colab

El paso 3 corre en Colab con CUDA (*Runtime > Change runtime type > GPU*). El notebook se abre
desde **File > Open notebook > GitHub**, pegando la URL del repo y eligiendo
`notebooks/03_train.ipynb`: Colab no abre notebooks del filesystem del runtime, así que no sirve clonar
primero. Lo que clona el repo es la celda de arranque del propio notebook, para que los módulos
compartidos y `data/` estén donde el código los espera. Después, *Runtime > Run all*.

Tres cosas que muerden en Colab:

- **No instalar el `torch` pinneado.** Colab ya trae uno compilado contra su CUDA; forzar otra versión
  es lento y puede romper la GPU. Instalar solo lo que falte. Los pines de `dev/requirements.txt` son
  para correr local.
- **El runtime se muere y se lleva `data/`.** Montar Drive y copiar a ahí los checkpoints (y, si se
  quiere ahorrar la descarga, `data/processed/`) antes de cerrar, o se pierde el entrenamiento:

  ```python
  from google.colab import drive
  drive.mount("/content/drive")
  !cp -r ../data/checkpoints /content/drive/MyDrive/<carpeta-del-proyecto>/
  ```
- **El dataset no está en el repo** (ver la sección 3). Se regenera corriendo los pasos 1 y 2 en el
  runtime (≈ 400 MB de descarga) o se restaura `data/processed/` desde Drive.

### Formato de los commits

```
<area>: breve descripción de lo que se hizo
```

`area` sale de esta lista cerrada:

| area | Para qué |
|---|---|
| `setup` | Estructura del repo, dependencias, configuración, hooks |
| `dataset` | Paso 1: descarga, filtrado, deduplicación y muestreo de skins |
| `preprocesamiento` | Paso 2: condiciones y tensores |
| `entrenamiento` | Paso 3: arquitectura del CVAE, fine-tuning y experimentos |
| `evaluacion` | Paso 4: métricas, fidelidad de la condición, figuras |
| `exportacion` | Paso 5: exportación del modelo a `prod/` |
| `app` | La app de Streamlit y su despliegue |
| `docs` | README, AGENTS.md, plan, informe |
| `fix` | Corrección de un bug, en cualquier área |

Ejemplos:

```
dataset: asigna el split por hash y valida los conteos
preprocesamiento: calcula is_slim y el color medio ponderado por alfa
entrenamiento: ajusta el encoder resnet18 en dos fases con lr diferenciado
fix: corrige la normalizacion del canal alfa en el encoder
app: agrega la interpolacion entre dos skins
```

La descripción va en castellano, en minúscula, sin punto final, y cuenta **qué se hizo** — no qué
archivo se tocó, que eso ya lo dice el diff. Si el commit necesita más contexto (una decisión, un
porqué), va en el cuerpo del mensaje, no estirando el título.

---

## 6. Documentación: tres documentos, un generador

**Cada paso que termina bien deja documentación.** Tres documentos con roles que no se pisan, todos
PDF, todos impresos por `docs/generar_pdf.py`:

| Documento | Rol | Se escribe | Páginas |
|---|---|---|---|
| `docs/pasos/NN_<paso>.pdf` | **Entender**: qué hace el código que corrió y por qué | a mano | 7 como techo |
| `docs/corridas/NN_<paso>.pdf` | **Probar**: el notebook ejecutado con sus outputs | generado | las que salgan |
| `docs/docGeneral_skinsMinecraftCvae.pdf` | El ciclo de vida completo, vivo | ensamblado | sin tope |

```
docs/   plan-proyecto.md, estilo.css y generar_pdf.py, la consigna de la cátedra (no se
        versiona), y:
        general/    narrativa por etapa: lo único que se redacta del documento general
        pasos/      NN_<paso>.html (fragmento, se versiona) + NN_<paso>.pdf
        corridas/   NN_<paso>.pdf (su .html es un intermedio y está en .gitignore)
```

### Secuencia al cerrar un paso

```bash
STEP=02_preprocess_and_dataset

# 0. borrar la salida que dejaron las corridas de prueba (los scripts no pisan destinos)
rm -rf data/skins ...           # lo que produce este paso, según la tabla de la sección 4

# 1. generar el notebook desde el script y ejecutarlo: queda con sus outputs
(cd dev && jupytext --to notebook -k skins-cvae --execute --output ../notebooks/$STEP.ipynb $STEP.py)
# 2. exportar la evidencia, lo único que necesita esos outputs
jupyter nbconvert --to html --no-prompt --output-dir docs/corridas notebooks/$STEP.ipynb
python docs/generar_pdf.py corridas/$STEP.html
# 3. actualizar docs/pasos/$STEP.html y reimprimirlo
python docs/generar_pdf.py pasos/$STEP.html
# 4. reensamblar el documento general
python docs/generar_pdf.py
# 5. limpiar los outputs: el notebook vuelve a quedar igual al del repo
jupyter nbconvert --clear-output --inplace notebooks/$STEP.ipynb
```

El orden importa: el 2 va antes del 5 porque la evidencia es lo único que necesita los outputs, y
el 5 abarata toda lectura posterior del notebook.

### Qué lleva cada documento

**Resumen** (`pasos/`): fragmento de HTML —solo el cuerpo: el envoltorio y el CSS los pone el
generador— con seis secciones fijas: qué hace el paso y por qué · contrato (qué lee, qué escribe) ·
el código bloque por bloque · decisiones y alternativas descartadas · resultados de la corrida
(`manifest.json` y figuras de `data/results/`) · verificaciones y errores conocidos. Reglas:

- **Arranca con la ficha de corrida** (fecha, entorno, versiones, semilla, `revision`): tiene que
  declarar qué corrida documenta, porque la de entrega se hace en Colab y puede no ser esta.
- **Las 7 páginas son techo, no objetivo:** los pasos 1, 2 y 5 se explican en 3 o 4. Lo que no entra
  va al documento general, que no tiene tope.
- **No transcribir el código completo:** se desactualiza solo y come la mitad de las páginas.
- Si cambió la corrida, **se actualiza solo la sección de resultados**.
- La etapa de la app lleva resumen igual (`06_app_y_despliegue.html`), aunque no tenga script: es
  el entregable de la etapa 4.

**Evidencia** (`corridas/`): no se redacta, sale de `nbconvert --to html --no-prompt`. Nombre sin
fecha y siempre sobrescrito: el historial de git ya guarda las versiones. La identifica su primera
página, el output de `config.imprimir_entorno()`. Se regenera cuando la corrida vale —antes de una
entrega, o si cambió el código—, no en cada prueba.

**Documento general**: **se ensambla, no se redacta.** El generador concatena los fragmentos de
`docs/general/` con los resumen de `docs/pasos/`, así que documentar un paso lo actualiza solo. Su
`.html` no se edita a mano (se regenera), y en `docs/general/` no se repite lo que dice un resumen.

---

## 7. La app (`prod/`)

```
prod/
├── app.py             Interfaz de Streamlit
├── utils.py           Carga del modelo y pre/posprocesamiento (copia fiel del de dev/)
├── tema.py            Estética del juego como CSS: tipografía, paleta, botones, fondo
├── visor3d.py         Visor 3D de la skin puesta en el jugador (CSS 3D, sin librerías)
├── fuentes/           Monocraft recortada a woff2 y su licencia (OFL 1.1)
├── .streamlit/        config.toml con los colores de los widgets
├── modelo.pth         Salida del paso 5
├── requirements.txt
└── README.md          Cómo clonar, instalar y ejecutar; URL de la app desplegada
```

Contrato de la app, con tres funciones:

- **Generar.** Controles: tipo de brazos (*classic* o *slim*), color medio (`st.color_picker`),
  semilla (de 0 a 9.999), temperatura (de 0,5 a 1,5, escala `z`) y cantidad de skins (de 1 a 6).
  Muestra una grilla de skins generadas con `z ~ N(0, I)` y la condición pedida.
- **Interpolar.** Dos skins de partida (semillas y condiciones) y un número de pasos: muestra la
  secuencia que resulta de interpolar **el latente y la condición**.
- **Subir una skin.** Acepta un PNG de 64x64 RGBA con `st.file_uploader`: la reconstruye con el
  encoder y deja **cambiarle la condición** (por ejemplo, pasarla a *slim* o recolorearla)
  manteniendo su latente.
- **Vista previa 3D** debajo del resultado de las tres funciones: la skin elegida puesta en el
  jugador, con brazos *classic* o *slim* y capa externa, que se gira y se anima en el navegador.
- **Posprocesamiento** de lo generado: alfa binarizado en 0,5, RGB en 0 donde alfa es 0, y, si se
  pidió *slim*, el bloque de la regla de `is_slim` forzado a transparente. Así el resultado es un PNG
  utilizable como skin.
- Cada skin se muestra ampliada **sin suavizado** (vecino más cercano) y se puede **descargar como el
  PNG real de 64x64**.
- Maneja los casos de error: archivo ilegible, tamaño distinto de 64x64 (incluida la skin vieja de
  64x32, que se rechaza con un mensaje claro) y modo de color sin canal alfa.
- Carga el modelo una sola vez con `@st.cache_resource` y corre en CPU, sin gradientes.
- El modelo se construye con `weights=None` y se le cargan los pesos de `modelo.pth`: la app **no
  descarga nada** de internet al arrancar.

`prod/requirements.txt` incluye `streamlit` (la versión pinneada, ver la sección 3), `torch` y
`torchvision` en versión **CPU** (con `--extra-index-url https://download.pytorch.org/whl/cpu`),
`pillow` y `numpy`, todos pinneados.

---

## 8. Convenciones al modificar el repo

- **No renombrar los scripts numerados** ni sus módulos compartidos sin actualizar todos los imports,
  los notebooks y este archivo.
- `config.py` es la **única fuente** de los parámetros del modelo, del entrenamiento y de la regla de
  `is_slim`. Si hay que tocar uno de ellos, cambia también en `prod/utils.py` (se copia, porque
  `prod/` no puede importar de `dev/`), hay que volver a correr los pasos que dependen de él hasta el
  5 y hay que regenerar la documentación de esos pasos.
- La **definición del modelo** vive en `dev/model_utils.py` y se **copia** a `prod/utils.py`. La
  prueba de humo del paso 5 existe para detectar cuándo las dos copias se separaron.
- Los scripts siguen un **contrato** en su docstring: qué lee y qué escribe. Mantenerlo actualizado si
  cambia.
- Un solo pin por dependencia en todo el repo. Si se bumpea una en `dev/`, bumpear la misma en
  `prod/`.
- `prod/requirements.txt` usa **torch CPU** porque Streamlit Cloud no tiene GPU. No meter ahí la rueda
  CUDA.
- `prod/` tiene que poder correr **solo**, sin `dev/` ni `data/`. No importar nada de `dev/` desde la
  app.
- **El conjunto de prueba se usa una sola vez**, en el paso 4. Elegir modelo o hiperparámetros mirando
  prueba invalida la evaluación.
- **Nunca editar un notebook de `notebooks/` a mano** ni abrir uno con outputs para revisarlo (ver la
  sección 5). Se edita el `.py` y se regenera.
- **Los PDFs se generan en local**, nunca desde un notebook: en Colab no hay Chrome headless.
- `docs/pasos/*.html` y `docs/general/*.html` son **fragmentos de cuerpo**, no documentos completos.
  El `docGeneral_....html` y los PDFs son generados: no se editan a mano.
- Escribir en castellano (código, docstrings, commits, docs).
- Archivos temporales fuera del repo, no en `data/`.

### Archivos críticos: confirmar antes de publicar

`AGENTS.md`, `CLAUDE.md` y `README.md` son los archivos que orientan a todo el que llega al repo.
**Si un cambio los toca, antes de hacer `git push` hay que mostrarle al usuario el diff entre lo
publicado y lo que está por subir, y esperar su confirmación.** No se publican cambios en estos tres
archivos por iniciativa propia.

**La regla se cumple a mano.** En este repo no hay ningún hook que la automatice, y de todos modos
otros agentes (Codex, Cursor, etc.) no ejecutan hooks de Claude Code: la regla escrita es la única
garantía que vale para todos.

---

## 9. Estado actual

Hecho:

- Este archivo y `docs/plan-proyecto.md`, con la estructura, las decisiones y el plan por etapa.
- `docs/generar_pdf.py` y `docs/estilo.css`, el generador de los tres documentos.
- Repositorio: `.gitignore`, `.gitattributes` con el filtro de `nbstripout`, `dev/requirements.txt`
  y `prod/requirements.txt` provisorio. El kernel `skins-cvae` se registra por máquina, no se
  versiona (ver la sección 5).
- `README.md`, con el objetivo del proyecto y la estructura de las carpetas.
- **Etapa 1 entregada:** `docs/general/00_problema_y_propuestas.html`, con las tres propuestas y la
  recomendación. Va en `general/` y no en `pasos/` porque la etapa no tiene script ni corrida que
  documentar: ocupa el hueco de intro del documento general, así que el entregable de la etapa y la
  primera parte del documento vivo son el mismo texto.
- **Los tres módulos compartidos de `dev/`:** `config.py` (rutas, parámetros, semillas, lectura de
  variables de entorno y `imprimir_entorno()`), `skin_utils.py` (decodificar, canonicalizar, hashear,
  condición, posprocesamiento y figuras; solo numpy y Pillow) y `model_utils.py` (el CVAE, la pérdida,
  el `Dataset`, y generar / reconstruir / interpolar; todo lo que es torch). No llevan notebook: son
  librerías, no pasos (ver la sección 5), y se documentan dentro del resumen de los pasos que los usan.
- **Los cinco pasos del pipeline**, cada uno con su script en `dev/`, su notebook generado y limpio,
  su resumen en `docs/pasos/` y su evidencia en `docs/corridas/`. Corren de punta a punta.
- **Cuatro entrenamientos** en Kaggle con una T4: E1 `frozen` (val 682,62), E2 `finetune` (438,29),
  E2′ `finetune` con la fase 2 alargada a 30 epochs (399,05) y E0 `scratch` (365,91). El resultado
  está en el resumen del paso 3: el fine-tuning aporta mucho sobre el encoder congelado, pero con el
  mismo presupuesto de epochs el modelo **sin preentrenar reconstruye mejor**. El paso 4 lo matiza:
  E2 respeta mejor la condición de color (15,54 contra 21,25 de error), que es lo que controla el
  usuario de la app.
- **Los cuatro checkpoints en `data/checkpoints/`** (`finetune`, `finetune_f2_largo`, `frozen` y
  `scratch`). E1 y E2′ se volvieron a correr el 12-dic-2026, una versión de Kaggle por experimento, y
  reprodujeron exactamente sus números. Verificados el 13-dic: ningún archivo repite SHA-256 ni MD5, y
  el experimento, el epoch y la pérdida de adentro de cada `mejor.pt` coinciden con su manifiesto.
- **Evaluación sobre prueba** de E2, E0 y E2′ (`data/results/`, `data/results/scratch/` y
  `data/results/finetune_f2_largo/`). De E2: pérdida 433,43, `is_slim` con accuracy 0,998 y MCC
  0,996, error de color 15,5 de 255. **E2′ mejora a E2 en todo:** pérdida 394,94, accuracy 0,999,
  MCC 0,998 y error de color 12,7. E1 `frozen` no se evalúa sobre prueba: no es candidato.
- **`prod/` completo y desplegado:** `app.py`, `utils.py` (copia de los módulos de `dev/`),
  `modelo.pth` (E2′ `finetune_f2_largo`, 58 MB, reexportado el 13-dic) y `README.md`. En
  **<https://skins-minecraft-vae-redes-neuronales-utn-frm.streamlit.app/>**.
- **El documento general**, 35 páginas, ensamblado con los siete fragmentos.

Pendiente, en orden:

1. **Poner la app en público.** Hoy redirige a `/-/login`: está desplegada como privada, así que
   quien abra el link sin sesión autorizada no la ve. Se cambia en *Settings > Sharing*.
2. Presentación final.

Dos deudas conocidas, anotadas donde corresponde:

- El entrenamiento de E2 **no convergió**: su mejor epoch fue el último. Alargar la fase 2 mejora,
  como mostró E2′, pero E2′ **tampoco convergió** (mejor epoch 49 de 50).
- `prod/requirements.txt` pinea torch 2.5.1+cpu y no la versión que guardó el checkpoint
  (2.11.0+cu130, la de Kaggle), contra lo que dice la sección 3. El motivo está escrito en el propio
  archivo: el entrenamiento fue en CUDA y la app corre en CPU, así que la rueda no podía coincidir, y
  2.5.1+cpu es la que la prueba de humo del paso 5 verificó cargando este modelo.
