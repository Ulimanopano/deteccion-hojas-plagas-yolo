# Detección de hojas y plagas con YOLO

Modelos YOLOv8 de **segmentación** para detectar plantas y hojas en video o con cámara en tiempo real, pensados para correr en una **Raspberry Pi 5**. Son la parte de visión del proyecto Botanic-G, que después cuenta las manchas de cada hoja y diagnostica la planta.

## Contenido

```
deteccion-hojas-plagas-yolo/
├── dataset/hojas/           ← imágenes y etiquetas para entrenar (*)
├── modelos/                 ← modelos entrenados .pt (*)
│   ├── hojas/               ← n, s, m, l, x y Hoja.pt
│   └── plantas/Planta.pt
├── entrenamiento/
│   ├── entrenar.py          ← entrenar de nuevo
│   ├── capturar_fotos.py    ← tomar fotos con la cámara para ampliar el dataset
│   └── configuraciones/     ← parámetros de los 7 entrenamientos anteriores
├── pruebas/
│   ├── probar_video.py      ← detección sobre un video
│   ├── probar_camara.py     ← detección en tiempo real con FPS
│   ├── comparar_modelos.py  ← confianza y velocidad de cada modelo
│   └── exportar_ncnn.py     ← versión rápida para Raspberry Pi
├── videos/                  ← videos de prueba (*)
└── resultados/              ← videos con detecciones y comparaciones (*)
```

(*) Por su tamaño, estas carpetas **no están en Git**. Se descargan desde la sección **Releases** del repositorio y se descomprimen en la raíz.

## Dataset

| | |
|---|---|
| Tarea | Segmentación de instancias |
| Clases | 1: `Hoja` |
| Imágenes | 521 PNG (406 entrenamiento / 115 validación) |
| Formato | YOLO (`images/` + `labels/`, polígonos) |

## Modelos

| Archivo | Arquitectura | Clase | Tamaño |
|---|---|---|---|
| `hojas/n.pt` | YOLOv8n-seg | Hoja | 6.8 MB |
| `hojas/s.pt` | YOLOv8s-seg | Hoja | 24 MB |
| `hojas/m.pt` | YOLOv8m-seg | Hoja | 55 MB |
| `hojas/l.pt` | YOLOv8l-seg | Hoja | 92 MB |
| `hojas/x.pt` | YOLOv8x-seg | Hoja | 144 MB |
| `hojas/Hoja.pt` | YOLOv8n-seg | Hoja | 40 MB |
| `plantas/Planta.pt` | YOLOv8n-seg | Planta | 6.8 MB |

`Planta.pt` es un **modelo externo**: lo compartió otra persona y su dataset no está incluido.

### Comparación (confianza promedio por detección)

| Modelo | Video de prueba | Video de plaga |
|---|---|---|
| n | 0.812 (1410 det.) | 0.737 (662 det.) |
| s | 0.818 (1593 det.) | 0.816 (892 det.) |
| m | **0.875** (1590 det.) | **0.859** (1214 det.) |
| l | 0.827 (1476 det.) | 0.828 (1154 det.) |
| x | 0.798 (1371 det.) | 0.681 (923 det.) |

Calculado a partir de `resultados/comparacion_modelos/` (los archivos `_P` son del video de plaga). `m` es el más preciso; `n` es el más rápido, pero en el video de plaga detecta cerca de la mitad de hojas. Para la Raspberry, `s` es un buen punto medio; mide la velocidad real con `pruebas/comparar_modelos.py`.

## Uso

```bash
pip install -r requirements.txt

python pruebas/probar_video.py --video videos/planta.mp4 --modelo modelos/hojas/s.pt
python pruebas/probar_camara.py --modelo modelos/hojas/n.pt
python pruebas/comparar_modelos.py --video videos/plaga.mp4
python entrenamiento/entrenar.py --modelo yolov8s-seg.pt --epocas 150
```

Cada script acepta `--help`.

## Raspberry Pi 5

1. Raspberry Pi OS de 64 bits y ventilador activo.
2. `pip install -r requirements.txt`
3. Exporta a NCNN en la propia Pi: `python pruebas/exportar_ncnn.py`
4. `python pruebas/probar_camara.py`: usa la versión NCNN si existe.

Para más velocidad, prueba `--imgsz 416` o `--imgsz 320` (hay que volver a exportar con el mismo valor) y compara la confianza antes de quedarte con uno.
