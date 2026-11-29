"""Prueba un modelo sobre un video y guarda otro video con las detecciones.

Uso:
    python pruebas/probar_video.py
    python pruebas/probar_video.py --video videos/planta.mp4 --modelo modelos/hojas/s.pt

Teclas: ESPACIO = pausa/continuar, Q = salir.
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", default="videos/matriz.mp4")
    p.add_argument("--modelo", default="modelos/hojas/n.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--sin-ventana", action="store_true", help="solo guardar el video (útil por SSH)")
    a = p.parse_args()

    video = RAIZ / a.video
    modelo = YOLO(str(RAIZ / a.modelo))
    salida = RAIZ / "resultados" / f"{video.stem}_{Path(a.modelo).stem}.avi"
    salida.parent.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir {video}")
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 20
    out = cv2.VideoWriter(str(salida), cv2.VideoWriter_fourcc(*"XVID"), fps_video, (ancho, alto))

    frames = detecciones = 0
    confs = []
    pausado = not a.sin_ventana
    inicio = time.time()
    if not a.sin_ventana:
        print("ESPACIO = iniciar/pausar, Q = salir")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = modelo.predict(frame, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        frames += 1
        detecciones += len(r.boxes)
        confs += [b.conf.item() for b in r.boxes]
        anotado = r.plot()
        out.write(anotado)

        if not a.sin_ventana:
            cv2.imshow("Prueba en video - ESPACIO=pausa Q=salir", anotado)
            tecla = cv2.waitKey(0 if pausado else 1) & 0xFF
            if tecla == ord(" "):
                pausado = not pausado
            elif tecla == ord("q"):
                break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    seg = time.time() - inicio
    print(f"\nFrames: {frames}  |  detecciones: {detecciones}  |  "
          f"confianza promedio: {sum(confs) / len(confs) if confs else 0:.3f}")
    if a.sin_ventana:
        print(f"Velocidad: {frames / seg:.1f} FPS")
    print(f"Video guardado en: {salida}")


if __name__ == "__main__":
    main()
