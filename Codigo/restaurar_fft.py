#!/usr/bin/env python3
"""Restaura una imagen en escala de grises con un filtro inverso regularizado.

Uso: python restaurar_fft.py imagen_borrosa.png imagen_restaurada.png
Modelo supuesto: desenfoque gaussiano espacial aproximadamente uniforme.
Dependencias: numpy y Pillow. No se recupera información que la imagen perdió.
"""
import argparse
import numpy as np
from PIL import Image, ImageOps

def transfer_gaussiana(shape, sigma):
    """Respuesta frecuencial gaussiana; sigma se expresa en pixeles."""
    alto, ancho = shape
    fy = np.fft.fftfreq(alto)[:, None]
    fx = np.fft.fftfreq(ancho)[None, :]
    radio2 = fx**2 + fy**2
    return np.exp(-2 * np.pi**2 * sigma**2 * radio2)

def restaurar(imagen, sigma, regularizacion):
    """Aplica FFT 2D, filtro regularizado e IFFT 2D."""
    # El reflejo reduce artefactos de borde por la periodicidad de la FFT.
    pad = max(8, int(np.ceil(4 * sigma)))
    padded = np.pad(imagen, ((pad, pad), (pad, pad)), mode='reflect')
    espectro = np.fft.fft2(padded)
    H = transfer_gaussiana(padded.shape, sigma)
    # Evita dividir por valores muy pequeños y amplificar demasiado el ruido.
    filtro = H / (H**2 + regularizacion)
    salida = np.fft.ifft2(espectro * filtro).real
    salida = salida[pad:-pad, pad:-pad]
    return np.clip(salida, 0, 255).astype(np.uint8)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('entrada', help='imagen borrosa (PNG, JPG, etc.)')
    parser.add_argument('salida', help='nombre del PNG restaurado')
    parser.add_argument('--sigma', type=float, default=2.4,
                        help='desenfoque gaussiano supuesto en pixeles (default: 2.4)')
    parser.add_argument('--k', type=float, default=0.012,
                        help='regularizacion: mayor valor reduce ruido y detalle (default: 0.012)')
    args = parser.parse_args()
    if args.sigma <= 0 or args.k <= 0:
        parser.error('--sigma y --k deben ser mayores que cero')
    img = ImageOps.grayscale(Image.open(args.entrada))
    pixels = np.asarray(img, dtype=np.float64)
    resultado = restaurar(pixels, args.sigma, args.k)
    Image.fromarray(resultado).save(args.salida)
    print(f'Imagen restaurada guardada en: {args.salida}')
    print(f'Parametros: sigma={args.sigma}, K={args.k}')
    print('El filtro supone desenfoque gaussiano uniforme; revisa visualmente el resultado.')

if __name__ == '__main__':
    main()
