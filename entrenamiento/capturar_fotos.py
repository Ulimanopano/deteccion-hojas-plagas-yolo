"""Captura fotos de la cámara (1 de cada 15 frames) para armar el dataset.
Se guardan en dataset/fotos_nuevas/ para etiquetarlas después.  ESPACIO = pausar/reanudar, Q = salir.
"""
import cv2
import os
from pathlib import Path
from datetime import datetime

CARPETA = Path(__file__).resolve().parent.parent / 'dataset' / 'fotos_nuevas'


def main():
    # Inicializar la cámara
    cap = cv2.VideoCapture(0)
    
    # Crear directorio para guardar las fotos si no existe
    CARPETA.mkdir(parents=True, exist_ok=True)
    
    # Variables de control
    running = True
    capturing = True
    frame_count = 0
    saved_count = 0
    
    print("Presiona ESPACIO para pausar/reanudar")
    print("Presiona 'q' para terminar")
    
    while running:
        # Capturar frame
        ret, frame = cap.read()
        if not ret:
            print("Error al capturar imagen")
            break
            
        # Mostrar frame
        cv2.imshow('Camara', frame)
        
        # Guardar solo cada 15 frames cuando está en modo captura
        if capturing and frame_count % 15 == 0:
            # Generar timestamp con formato: YYYYMMDD_HHMMSS_microsegundos
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = str(CARPETA / f'foto_{timestamp}.jpg')
            cv2.imwrite(filename, frame)
            saved_count += 1
        
        frame_count += 1
        
        # Capturar tecla presionada
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord(' '):  # Espacio
            capturing = not capturing
            print("Captura " + ("reanudada" if capturing else "pausada"))
        
        if key == ord('q'):  # Q
            running = False
    
    # Liberar recursos
    cap.release()
    cv2.destroyAllWindows()
    print(f"Total de fotos guardadas: {saved_count}")

if __name__ == "__main__":
    main()