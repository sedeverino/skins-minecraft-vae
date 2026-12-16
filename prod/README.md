# Generador de skins de Minecraft — la app

Interfaz de Streamlit sobre un **autoencoder variacional condicional (CVAE)** cuyo
encoder es una **ResNet18 preentrenada en ImageNet y ajustada**. Genera skins de
Minecraft de 64×64 RGBA pidiéndole el tipo de brazos y el color medio.

Esta carpeta es **autocontenida**: no importa nada de `dev/` ni necesita `data/`.
Es lo único que hace falta para desplegar.

```
prod/
├── app.py             la interfaz
├── utils.py           el modelo y el pre/posprocesamiento (copia fiel de dev/)
├── tema.py            la estética del juego: tipografía pixelada, paleta, botones
├── visor3d.py         el visor 3D de la skin puesta en el jugador
├── fuentes/           Monocraft recortada a woff2, con su licencia (OFL 1.1)
├── .streamlit/        config.toml con los colores del tema
├── modelo.pth         el modelo entrenado — 58 MB
├── requirements.txt
└── README.md
```

**App desplegada:** <https://skins-minecraft-vae-redes-neuronales-utn-frm.streamlit.app/>

## Correrla

Hace falta **Python 3.11 o 3.12** (Streamlit no soporta 3.10 desde la 1.66).

```bash
git clone https://github.com/sedeverino/skins-minecraft-vae
cd skins-minecraft-vae
pip install -r prod/requirements.txt
streamlit run prod/app.py
```

Arranca en CPU y **no descarga nada de internet**: el encoder se construye con
`weights=None` y los pesos salen de `modelo.pth`.

## Qué hace

| Pestaña | Qué hace |
|---|---|
| **Generar** | Muestrea `z ~ N(0, I)` y decodifica con la condición que pidas: tipo de brazos, color medio, semilla (de 0 a 9.999), temperatura (de 0,5 a 1,5) y de 1 a 6 skins. La semilla hace el resultado repetible; la temperatura escala el latente: baja da skins más prolijas, alta más variadas. |
| **Interpolar** | Interpola **el latente y la condición a la vez** entre dos skins. Si solo se moviera el latente, el tipo de brazos y el color saltarían de golpe en el medio. |
| **Subir una skin** | Codifica un PNG de 64×64 RGBA a su latente y lo vuelve a decodificar con **otra** condición: así se la pasa a *slim* o se la recolorea sin perder quién es. |

Debajo de cada resultado hay una **vista previa 3D**: se elige una de las skins y
se la ve puesta en el jugador, con brazos *classic* o *slim* según corresponda.
Se arrastra para girarla, y tiene botones para girar sola, caminar, mostrar u
ocultar la capa externa (sombrero, campera, mangas) y ver el frente o la espalda.
Está hecha con transformaciones 3D de CSS, sin WebGL ni librerías: cada cara de
cada caja del jugador es un `div` cuyo fondo es la región del atlas que le toca.
Corre en el navegador, así que moverla no recalcula nada en el servidor.

## La estética

La interfaz imita la del juego sin copiar ninguno de sus recursos. La tipografía
es [Monocraft](https://github.com/IdreesInc/Monocraft) (SIL Open Font License 1.1),
recortada al alfabeto latino y embebida en base64. Los colores son los del texto del
juego, el gris de los paneles del inventario y el verde del pasto. El fondo de
tierra es una baldosa de 16×16 generada al vuelo con una semilla fija. Nada se
descarga de internet. Todo el estilo está en `tema.py`, que lo inyecta como CSS:
funciona aunque no se lea `.streamlit/config.toml`, que solo pinta los acentos de
los widgets.

Cada skin se muestra ampliada **sin suavizado** —interpolar pixel art lo arruina— y
se descarga como el PNG real de 64×64, usable en el juego.

## El posprocesamiento no es cosmético

Lo que sale del decoder tiene alfa continuo y color donde debería haber
transparencia. Antes de mostrarlo se le aplica, con los mismos números con los que
se entrenó (vienen dentro de `modelo.pth`):

- el **alfa se binariza** en 0,5, porque una skin del juego no tiene semitransparencias;
- el **RGB se pone en 0** donde el alfa quedó en 0;
- si se pidió *slim*, el **bloque de la regla se fuerza a transparente**, para que la
  skin sea slim de verdad y no «casi».

## El modelo

| | |
|---|---|
| Arquitectura | `cvae-resnet18-convtranspose`, 15.188.932 parámetros |
| Latente | 128 dimensiones |
| Condición | `[is_slim, mean_r, mean_g, mean_b]`, derivada de la propia imagen |
| Entrenamiento | Kaggle, Tesla T4 — 20 epochs con el encoder congelado + 30 con todo descongelado (E2′) |
| Fidelidad de `is_slim` | accuracy 0,999 · F1 macro 0,999 · MCC 0,998 |
| Error del color medio | 12,7 de 255 |
| RMSE de reconstrucción | 36,1 de 255 |

Las métricas salen del paso 4 del pipeline, medidas una sola vez sobre el conjunto
de prueba. Están dentro de `modelo.pth` y la app las muestra en la barra lateral.

**Las reconstrucciones salen borrosas**, y es inherente al diseño: el término de
reconstrucción es un error cuadrático, que ante la duda entre dos píxeles plausibles
devuelve el promedio de los dos. En pixel art se nota más que en fotos.

## Entrenar o reproducir

Esta carpeta solo ejecuta el modelo. Todo el pipeline —descarga del dataset,
preprocesamiento, entrenamiento, evaluación y exportación— vive en `dev/`, y está
explicado en el [README del repo](../README.md) y en `AGENTS.md`.
