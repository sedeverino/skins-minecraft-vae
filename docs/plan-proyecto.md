# Plan del TP Integrador: Generador de Skins de Minecraft con VAE Condicional

**Materia:** Redes Neuronales Profundas, Ingeniería en Sistemas de Información (UTN FRM)
**Proyecto:** Generador de skins de Minecraft con un CVAE (encoder ResNet18 preentrenado), PyTorch y Streamlit
**Dataset principal:** `javi22/minecraft-skins` (Hugging Face), subconjunto de 30.000 skins únicas de 64x64

> Las fechas del PDF de la consigna corresponden a 2025. Este plan está organizado **por etapa**, no
> por semana ni por fecha: cada etapa se cierra con su entregable y se avanza a la siguiente.

---

## Idea general

Una skin de Minecraft es una imagen de **64x64 píxeles RGBA** donde cada región del atlas tiene un
significado fijo (cabeza, torso, brazos, piernas). Un **autoencoder variacional condicional (CVAE)**
aprende a comprimir esas skins en un espacio latente de 128 dimensiones y a reconstruirlas, y la
**condición** le permite controlar qué se genera.

```
skin 64x64 RGBA ──► encoder ResNet18 (fine-tuning) ──┐
condición c ─────────────────────────────────────────┴─► mu, logvar ──► z (128)
c = [is_slim, color medio R, G, B]                                        │
                                                                          ▼
                                       skin generada 64x64 RGBA ◄── decoder (ConvT) ◄── [z, c]
```

- **Generar:** se muestrea `z ~ N(0, I)` y se elige la condición (brazos *classic* o *slim*, y color
  medio).
- **Interpolar:** se recorre el espacio latente entre dos skins.
- **Editar:** se codifica una skin subida, se le cambia la condición y se decodifica con el mismo `z`.

El **encoder es una ResNet18 preentrenada en ImageNet y ajustada** (con `conv1` adaptada a 4 canales),
que es lo que cumple el requisito de fine-tuning de la cátedra. El decoder es propio.

---

## Requisitos de la cátedra (no negociables)

| Requisito | Estado en este repo |
|---|---|
| Fine-tuning de un modelo preentrenado (**no** usarlo tal cual) | ResNet18 con pesos de ImageNet como encoder, ajustada en `dev/03_train.py` |
| Entrenamiento en **PyTorch** | `dev/03_train.py` |
| Dataset público | `javi22/minecraft-skins` en Hugging Face (ver la etapa 1 por la licencia) |
| Interfaz en **Streamlit**, funcional (no hace falta UI elaborada) | `prod/app.py`: generar, interpolar, subir una skin y vista previa 3D |
| Desplegada en hosting gratuito (se recomienda Streamlit Cloud), con la URL en el README | Streamlit Community Cloud, pública: <https://skins-minecraft-vae-redes-neuronales-utn-frm.streamlit.app/> |
| Estructura `data/` + `dev/` + `prod/` | ver `AGENTS.md` (con `notebooks/` y `docs/` de más) |
| `prod/` con `app.py`, `utils.py`, `requirements.txt`, `README.md` y `modelo.pth` | completo (más `tema.py`, `visor3d.py` y `fuentes/`) |
| Notebooks que documenten dataset, entrenamiento y evaluación | `notebooks/`, generados desde los scripts de `dev/`, con su evidencia en `docs/corridas/` |
| Presentación final en PowerPoint (15 min) con demo en vivo | pendiente |

---

## Resumen de etapas

| Etapa | Foco | Pasos del pipeline | Entregable |
|---|---|---|---|
| 1 | Elección de dataset y definición de la app | — | Documento con 3 propuestas |
| 2 | Dataset en PyTorch y preprocesamiento | 1 y 2 | Notebooks 01 y 02 + datos preparados |
| 3 | Entrenamiento y selección del mejor modelo | 3 y 4 | Notebooks 03 y 04 + modelo entrenado |
| 4 | Interfaz y despliegue | 5 | Repo en GitHub + app en Streamlit Cloud |
| 5 | Presentación final | — | PowerPoint de 15 min + demo en vivo |

Los pasos del pipeline son `01_download_and_extract`, `02_preprocess_and_dataset`, `03_train`,
`04_evaluate_model` y `05_export_model`. Cada paso es un script en `dev/` y su notebook se genera de
él (ver `AGENTS.md`).

---

## Etapa 1: Elección del dataset y definición de la aplicación

**Entregable:** documento con la descripción del problema, el dataset y la aplicación propuesta. **Hay
que presentar tres opciones** (el profesor elige una).

### Tareas
1. Confirmar que el dataset es accesible: abrir `javi22/minecraft-skins` y bajar un shard de prueba.
2. Mirar a ojo unas 20 skins y confirmar que la regla de `is_slim` las clasifica bien.
3. Definir el problema: generación condicional de skins con un VAE.
4. Elegir las métricas (ver la etapa 3) y la arquitectura candidata.
5. Identificar riesgos y cómo mitigarlos.
6. Redactar el documento con tres opciones.

### Sobre el dataset
- **19.973.824 skins** en 80 archivos parquet de 250.000 filas (32,2 GB en total). Columnas: `id`,
  `image` (PNG RGBA), `width`, `height` y `type`.
- Se usan solo las de `type == "64x64"` (17.001.398). Las de 64x32 son del formato viejo.
- **No se baja todo:** alcanza con **un shard (≈ 400 MB)** y de ahí se toma la muestra.
- **Licencia:** figura como `other`, con los mismos términos que el dataset fuente
  (`nyuuzyou/Minecraft-Skins-20M`), con fines de investigación y educación. Mencionarlo en el
  documento y no republicar el subset.

### Opciones sugeridas para presentar
- **Opción A (recomendada):** CVAE de skins de Minecraft con encoder ResNet18 preentrenado.
- **Opción B:** detección de anomalías con un VAE sobre Fashion-MNIST (se descarga con
  `torchvision.datasets`), también con encoder ResNet18 preentrenado. Alternativa de bajo riesgo.
- **Opción C:** clasificador de género musical con GTZAN, fine-tuning de ResNet18 sobre espectrogramas.

### Estructura sugerida del documento
1. Problema y motivación
2. Las tres opciones (cada una con dataset, modelo propuesto, app, dificultad y riesgos)
3. Opción recomendada por el grupo
4. Plan por etapas

### Riesgos conocidos (mencionarlos suma)
- **Borrosidad.** Los VAE tienden a producir imágenes suavizadas, y en pixel art eso se nota. Mitigación:
  `β` bajo, más dimensiones latentes, probar L1 en lugar de MSE y binarizar el alfa al generar.
- **Colapso del posterior** (el KL cae a cero y el latente deja de usarse). Mitigación: calentamiento de
  `β` y vigilar las unidades activas.
- **Condición poco obedecida.** Es lo que mide la fidelidad de `is_slim` y del color en la evaluación.
- **Duplicados casi exactos** entre particiones: se eliminan los exactos por hash, pero no las skins
  parecidas. Declararlo como limitación.
- **Sesgo del dataset:** las skins de la comunidad se concentran en ciertos estilos y el modelo lo
  refleja.
- **Regla de `is_slim` heurística:** puede fallar en skins raras. Revisarla a ojo.

### Checklist de la etapa
- [ ] Dataset accesible y shard de prueba descargado
- [ ] Regla de `is_slim` revisada sobre unas 20 skins
- [ ] Tres opciones redactadas
- [ ] Roles del grupo definidos
- [ ] Repositorio de GitHub creado con la estructura `data/`, `dev/`, `notebooks/`, `prod/`, `docs/`

---

## Etapa 2: Creación del dataset en PyTorch

**Entregable:** dataset preprocesado y código de preparación de datos, documentado en los notebooks 01
y 02 (generados desde `dev/`).

### Tareas
1. **Paso 1: `01_download_and_extract.py`.**
   - Bajar el shard con `huggingface_hub` y registrar la `revision`.
   - Filtrar `type == "64x64"`, decodificar los PNG y **canonicalizar** (RGB = 0 donde alfa = 0).
   - Descartar skins totalmente transparentes y **deduplicar por SHA-256**.
   - Muestrear 30.000 skins únicas con semilla fija.
   - **Asignar el split por hash** (80 / 10 / 10) y guardar `data/skins/` con su `manifest.csv`.
2. **Exploración (EDA):**
   - Cantidad de skins por split y tasa de duplicados descartados.
   - Proporción de skins *slim* contra *classic*.
   - Histograma del color medio.
   - Una grilla de skins al azar de cada split.
3. **Paso 2: `02_preprocess_and_dataset.py`.**
   - Calcular la condición `[is_slim, mean_r, mean_g, mean_b]` de cada skin.
   - Guardar `train.pt`, `val.pt` y `test.pt` (imágenes en `uint8`, condiciones en `float32`) y el
     `manifest.json`.
   - Clase `Dataset` de PyTorch (`cargar_split()`) y `DataLoader` con batch size, `shuffle` y
     `num_workers`.
4. **Sin data augmentation:** un espejado o una rotación del atlas no da una skin válida. Dejarlo
   escrito y justificado.
5. Documentar cada decisión en los notebooks con su justificación.

### Archivos esperados
- `dev/01_download_and_extract.py` y `dev/02_preprocess_and_dataset.py`, con sus notebooks en `notebooks/`
- `dev/config.py` y `dev/skin_utils.py` (decodificar, canonicalizar, hash, `is_slim`, color medio)
- `data/processed/` con los tensores y el manifiesto (no se versiona)

### Checklist de la etapa
- [ ] Split por hash, sin hashes repetidos entre particiones
- [ ] Tamaños de split cerca de 80 / 10 / 10
- [ ] Condición calculada y distribución revisada (¿hay suficientes skins *slim*?)
- [ ] Un batch visualizado con su condición para validar que todo es coherente
- [ ] Scripts ejecutables de principio a fin, y notebooks generados al día

---

## Etapa 3: Entrenamiento y selección del mejor modelo

**Entregable:** modelo entrenado, resultados de evaluación y justificación de la selección, documentado
en los notebooks 03 y 04.

### El modelo
- **Encoder:** ResNet18 (`IMAGENET1K_V1`) con `conv1` de 4 canales (el alfa se inicializa con el promedio
  de los filtros RGB) y sin `maxpool`. Su salida (512) se concatena con la condición y alimenta `mu` y
  `logvar`.
- **Decoder:** `[z, c]` → capa lineal → 4 bloques de convolución transpuesta (4→8→16→32→64) → `sigmoid`.
- **Pérdida:** MSE de reconstrucción sumado por imagen + `β · KL`, con calentamiento lineal de `β`.

### Tareas
1. **Experimentos.** Comparar al menos estas tres configuraciones:

| Experimento | Encoder | Estrategia | Para qué sirve |
|---|---|---|---|
| E0 (`scratch`) | ResNet18 sin preentrenar | Entrenamiento completo | *Baseline*: qué aporta el preentrenamiento |
| E1 (`frozen`) | ResNet18 preentrenada | Encoder congelado, solo cabezas y decoder | Qué tanto alcanza con las features de ImageNet |
| E2 (`finetune`) | ResNet18 preentrenada | Fase 1 congelado + fase 2 descongelado, con lr más bajo | La configuración candidata |

2. **Ajuste de hiperparámetros** sobre E2: `β` (por ejemplo 0,5 y 1), dimensión del latente (64 o 128),
   learning rates de cada fase, batch size y cantidad de epochs. Registrar cada corrida en una tabla,
   aunque falle: sirve para la justificación.
3. **Evaluación** (paso 4, sobre el conjunto de **prueba**, una sola vez):
   - **Reconstrucción y latente:** MSE de reconstrucción, MAE del alfa, pérdida con `β = 1`, KL por
     dimensión y unidades activas.
   - **Fidelidad a la condición `is_slim`:** se generan unas 2.000 skins pidiendo *classic* o *slim* y
     se mide, con la misma regla de detección, **Accuracy, macro F1, MCC, precision y recall**.
   - **Fidelidad del color:** error absoluto medio entre el color pedido y el medido.
4. **Figuras para el informe:** reconstrucciones (original contra reconstrucción), muestras por
   condición e interpolación entre dos skins.
5. **Selección:** elegir el modelo por la **pérdida de validación con `β = 1`**, con el mismo criterio
   en todos los experimentos. Justificar además con la fidelidad de la condición, el tamaño del archivo
   y la velocidad de inferencia, que importan para Streamlit Cloud.
6. **Guardar** el mejor checkpoint (el paso 5 lo exporta a `prod/modelo.pth`).

> Las cinco métricas de clasificación miden **si el modelo respeta la condición `is_slim`**, no la
> calidad visual de las skins. La calidad se evalúa con la reconstrucción, el KL y las figuras.

### Consejos prácticos
- Entrenar en la GPU gratuita de Colab (el paso 3 no lo corre ningún agente) y copiar los checkpoints a
  Drive antes de cerrar la sesión.
- Probar primero con `SMOKE=1` para validar el código en CPU en menos de un minuto.
- Si el KL se va a cero, subir el calentamiento de `β` o bajarlo; si las skins salen muy borrosas, bajar
  `β` o probar L1.
- Fijar semillas para poder reproducir los resultados.

### Checklist de la etapa
- [ ] E0, E1 y E2 entrenados y comparados
- [ ] Tabla de resultados con las métricas de cada experimento
- [ ] Unidades activas revisadas (sin colapso del posterior)
- [ ] Prueba evaluada una sola vez
- [ ] Figuras de reconstrucción, muestras e interpolación generadas
- [ ] Checkpoint guardado y copiado a Drive

---

## Etapa 4: Interfaz y despliegue en Streamlit Cloud

**Entregable:** proyecto completo en GitHub, con la app desplegada y su URL.

### Estructura del repositorio
```
repo/
├── data/                  # no se versiona; la crean los scripts
├── dev/                   # fuente de verdad: scripts .py del pipeline y módulos compartidos
│   ├── config.py
│   ├── skin_utils.py
│   ├── model_utils.py
│   └── 01_download_and_extract.py ... 05_export_model.py
├── notebooks/             # un .ipynb por script, generado con jupytext y guardado limpio
├── prod/
│   ├── app.py             # interfaz de Streamlit
│   ├── modelo.pth         # pesos del modelo entrenado
│   ├── utils.py           # carga del modelo y pre/posprocesamiento
│   ├── requirements.txt
│   └── README.md
└── docs/                  # plan, resúmenes por paso y documento general
```

### Tareas de la aplicación
1. **`05_export_model.py`:** exportar el mejor checkpoint a `prod/modelo.pth` y pasar la prueba de humo
   (misma salida que `dev/`, archivo de menos de 100 MB).
2. **`utils.py`:** definición del modelo (copia fiel de `dev/model_utils.py`), carga de `modelo.pth` con
   `weights=None`, y funciones de generar, interpolar y reconstruir, con el posprocesamiento
   (alfa binarizado, RGB en 0 donde alfa es 0, bloque de `is_slim` transparente si se pidió *slim*).
3. **`app.py`** con tres funciones:
   - **Generar:** tipo de brazos, color medio (`st.color_picker`), semilla y cantidad de skins.
   - **Interpolar:** dos skins de partida y un número de pasos, interpolando latente y condición.
   - **Subir una skin:** PNG de 64x64 RGBA, reconstrucción y cambio de condición con el mismo latente.
4. Mostrar cada skin ampliada **sin suavizado** y con botón de **descarga del PNG real de 64x64**.
5. Mensajes claros ante archivos inválidos (ilegibles, tamaño distinto de 64x64, sin canal alfa) y
   carga del modelo una sola vez con `@st.cache_resource`.
6. **`requirements.txt`:** `streamlit` (versión pinneada, confirmada con `pip index versions`), `torch` y
   `torchvision` en **versión CPU** (`--extra-index-url https://download.pytorch.org/whl/cpu`), `pillow`
   y `numpy`. Pinear `torch` y `torchvision` a las versiones que guardó el checkpoint.
7. **`README.md`:** descripción, cómo clonar el repo, instalar dependencias y ejecutar
   (`streamlit run prod/app.py`), más la URL de la app.
8. Probar la app **en local** y, si se puede, cargar una skin generada en el juego para ver que sirve.

### Despliegue
1. Subir todo a GitHub (repo público).
2. En Streamlit Community Cloud: conectar GitHub, elegir el repo y la rama, y como archivo principal
   `prod/app.py`. Elegir la misma versión de Python que se usó en local (3.11 o 3.12).
3. Verificar que se instalen las dependencias y que el modelo cargue sin descargar nada.
4. Probar la URL pública desde otro dispositivo.
5. Tener en cuenta que las apps gratuitas "duermen" si no se usan: abrirla unos minutos antes de la
   presentación.

### Checklist de la etapa
- [ ] `prod/modelo.pth` exportado y con la prueba de humo en verde
- [ ] App funcionando en local con sus tres funciones
- [ ] Posprocesamiento verificado (la skin descargada es un PNG 64x64 válido)
- [ ] Repo con la estructura pedida
- [ ] App desplegada y URL incluida en el README
- [ ] Probada desde otro dispositivo

---

## Etapa 5: Presentación final (15 minutos)

**Entregable:** presentación en PowerPoint con demo en vivo de la app desplegada.

### Estructura sugerida (≈ 15 min)
| Bloque | Tiempo | Contenido |
|---|---|---|
| Problema y motivación | 1 min | Qué se genera y por qué un VAE condicional |
| Dataset | 2 min | `javi22/minecraft-skins`, shard y muestra, deduplicación, split por hash, limitaciones |
| Creación del dataset | 2 min | Canonicalización, condición, tensores |
| Entrenamiento | 4 min | E0 contra E1 y E2, `β`, métricas, fidelidad de la condición, figuras |
| Interfaz y despliegue | 2 min | Streamlit, estructura del repo, Streamlit Cloud |
| Demo en vivo | 3 min | Generar, interpolar, subir una skin y cambiarle la condición |
| Conclusiones | 1 min | Resultados, limitaciones y trabajo futuro |

### Consejos
- Preparar **una o dos skins para subir** de antemano y tener ya elegidas semillas que den buenos
  resultados y una que dé un resultado malo para comentarlo.
- Tener un **plan B** por si falla internet o la app está dormida: capturas de pantalla o un video corto
  de la demo, y la app corriendo en local.
- Mostrar grillas **generadas por el modelo**, no volcados del dataset.
- Repartir las secciones entre los integrantes y ensayar con cronómetro.
- Mostrar un fallo (borrosidad, o una condición poco obedecida) y explicarlo demuestra que se entiende
  el modelo.

---

## Si el tiempo no alcanza (orden de recorte)

Si hay que acortar, conservar en este orden y recortar de abajo hacia arriba:

1. Pasos 1 y 2 con una muestra más chica (por ejemplo `N_SKINS=10000`): el resto del pipeline no cambia.
2. Un solo experimento, **E2**, para cumplir el fine-tuning, y E0 si alcanza la GPU.
3. App con **Generar** y **descarga**; después **Interpolar**.
4. Despliegue en Streamlit Cloud con la URL en el README.
5. Lo demás: **Subir una skin**, comparación E1, ajuste de `β`, documentación en PDF por paso.

---

## División de roles sugerida (grupo de hasta 4)

| Rol | Responsabilidad principal |
|---|---|
| Datos | Pasos 1 y 2, EDA, condición, `Dataset` y `DataLoader` |
| Modelado | Paso 3, experimentos, hiperparámetros y evaluación (paso 4) |
| Aplicación | Paso 5, `app.py`, `utils.py` y despliegue |
| Documentación | README, documento de la etapa 1, resúmenes y presentación |

Todos deberían entender todas las etapas, ya que la presentación y la defensa pueden preguntar por
cualquiera.

---

## Mejoras opcionales (si sobra tiempo)
- Condicionar también por el color del pelo o de la remera, calculado desde regiones del atlas.
- Comparar con un VAE sin condición y mostrar qué aporta controlar la generación.
- Probar `β` más bajo y L1 para reducir la borrosidad.
- Usar más shards para una muestra más grande y más variada.
- Agregar en la app una vista previa en 3D de la skin.
