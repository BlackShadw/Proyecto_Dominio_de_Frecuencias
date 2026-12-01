"""Interfaz gráfica para explorar la restauración de imágenes con FFT.

Requisitos: Python 3, NumPy, Pillow y Tkinter.
Inicia con una imagen de ejemplo; desde 'Abrir imagen…' permite cargar una fotografía propia.
"""
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk

# Rutas base del proyecto y banco de ejemplos con referencia conocida
BASE = Path(__file__).resolve().parents[1]
DEMO_IMAGE = BASE / "Datos" / "imagen_borrosa_sintetica.png"
EXAMPLE_DIR = BASE / "Datos" / "Ejemplos"
EXAMPLES = {
    "Escena geométrica": (DEMO_IMAGE, BASE / "Datos" / "imagen_referencia_sintetica.png", 2.4, 0.012),
    "Ciudad": (EXAMPLE_DIR / "ciudad_detalle_borrosa.png", EXAMPLE_DIR / "ciudad_detalle_referencia.png", 2.6, 0.012),
    "Textura fina": (EXAMPLE_DIR / "textura_fina_borrosa.png", EXAMPLE_DIR / "textura_fina_referencia.png", 2.8, 0.0001),
    "Documento y gráfica": (EXAMPLE_DIR / "documento_grafica_borrosa.png", EXAMPLE_DIR / "documento_grafica_referencia.png", 2.6, 0.001),
}

# Paleta de colores de la interfaz
COLORS = {
    "bg": "#F2F6F4", "card": "#FFFFFF", "ink": "#152C3A",
    "muted": "#617782", "green": "#087F78", "light": "#DDEFE9",
    "line": "#DCE7E3", "dark": "#122A36", "lime": "#BCEBD8",
}


def frequency_response(shape, sigma):
    """Construye la función de transferencia gaussiana H(fx, fy) en el dominio de frecuencias."""
    height, width = shape
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.fftfreq(width)[None, :]
    return np.exp(-2 * np.pi**2 * sigma**2 * (fx**2 + fy**2))


def restore_fft(image, sigma, regularization):
    """Aplica FFT 2D, filtro inverso regularizado e IFFT 2D para estimar la imagen nítida."""
    pixels = np.asarray(image.convert("L"), dtype=np.float64)
    # Limita el tamaño máximo de trabajo para mantener fluidez en tiempo real.
    working = Image.fromarray(np.uint8(pixels))
    working.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    pixels = np.asarray(working, dtype=np.float64)

    # El padding reflejado reduce artefactos periódicos en los bordes de la imagen.
    pad = max(8, int(np.ceil(4 * sigma)))
    padded = np.pad(pixels, ((pad, pad), (pad, pad)), mode="reflect")

    transfer = frequency_response(padded.shape, sigma)
    spectrum = np.fft.fft2(padded)
    filter_response = transfer / (transfer**2 + regularization)

    result = np.fft.ifft2(spectrum * filter_response).real
    result = result[pad:-pad, pad:-pad]
    return Image.fromarray(np.uint8(np.clip(result, 0, 255)))


def spectrum_preview(image):
    """Genera una visualización logarítmica de la magnitud FFT con frecuencias bajas al centro."""
    pixels = np.asarray(image.convert("L"), dtype=np.float64)
    small = Image.fromarray(np.uint8(pixels))
    small.thumbnail((640, 640), Image.Resampling.LANCZOS)

    f = np.fft.fftshift(np.fft.fft2(np.asarray(small, dtype=np.float64)))
    magnitude = np.log1p(np.abs(f))
    lo, hi = np.percentile(magnitude, (2, 99.7))
    normalized = np.clip((magnitude - lo) / max(hi - lo, 1e-8), 0, 1)
    return Image.fromarray(np.uint8(normalized * 255)).convert("RGB")


class FFTExplorer(tk.Tk):
    """Ventana principal de la aplicación gráfica para restauración con FFT."""

    def __init__(self):
        super().__init__()
        self.title("Frecuencia · Restauración de imágenes con FFT")
        self.geometry("1220x820")
        self.minsize(980, 700)
        self.configure(bg=COLORS["bg"])

        self.input_path = None
        self.original = None
        self.restored = None
        self.reference = None
        self._photos = []
        self._refresh_job = None

        self._make_styles()
        self._make_header()
        self._make_tabs()
        self._make_statusbar()

        # Carga la escena sintética por defecto al iniciar
        if DEMO_IMAGE.exists():
            self.example_var.set("Escena geométrica")
            self.load_example()

    def _make_styles(self):
        """Configura los estilos visuales de pestañas y controles deslizantes."""
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TNotebook", background=COLORS["bg"], borderwidth=0)
        style.configure("TNotebook.Tab", padding=(18, 10), background=COLORS["bg"],
                        foreground=COLORS["muted"], font=("Segoe UI", 10, "bold"))
        style.map("TNotebook.Tab", background=[("selected", COLORS["card"])],
                  foreground=[("selected", COLORS["green"])])
        style.configure("Horizontal.TScale", background=COLORS["card"], troughcolor=COLORS["light"])

    def _make_header(self):
        """Construye el encabezado superior con el título de la unidad."""
        header = tk.Frame(self, bg=COLORS["dark"], padx=24, pady=15)
        header.pack(fill="x")
        row = tk.Frame(header, bg=COLORS["dark"])
        row.pack(fill="x")
        tk.Label(row, text="ƒ", bg=COLORS["green"], fg=COLORS["lime"],
                 font=("Cambria Math", 24, "bold"), width=2, pady=2).pack(side="left")
        titlebox = tk.Frame(row, bg=COLORS["dark"])
        titlebox.pack(side="left", padx=12)
        tk.Label(titlebox, text="Frecuencia", bg=COLORS["dark"], fg="white",
                 font=("Segoe UI", 19, "bold")).pack(anchor="w")
        tk.Label(titlebox, text="UNIDAD III  ·  DOMINIO DE FRECUENCIAS",
                 bg=COLORS["dark"], fg="#B5D6CD", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        tk.Label(row, text="FFT  /  IMÁGENES", bg=COLORS["dark"], fg="#B5D6CD",
                 font=("Consolas", 10)).pack(side="right", padx=6)

    def _make_tabs(self):
        """Inicializa el contenedor principal de trabajo."""
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=22, pady=(12, 5))
        self.work_tab = tk.Frame(self.tabs, bg=COLORS["bg"])
        self.tabs.add(self.work_tab, text="Restaurar imagen")
        self._make_workspace()

    def _button(self, parent, text, command, primary=False):
        """Crea un botón estilizado según la paleta de la aplicación."""
        bg = COLORS["green"] if primary else COLORS["card"]
        fg = "white" if primary else COLORS["ink"]
        return tk.Button(parent, text=text, command=command, bg=bg, fg=fg,
                         activebackground="#066B65" if primary else COLORS["light"],
                         activeforeground="white" if primary else COLORS["ink"],
                         relief="flat", cursor="hand2", padx=15, pady=9,
                         font=("Segoe UI", 10, "bold"), bd=0)

    def _card(self, parent, title, subtitle):
        """Crea una tarjeta visual para desplegar cada etapa de la imagen."""
        card = tk.Frame(parent, bg=COLORS["card"], highlightbackground=COLORS["line"],
                        highlightthickness=1)
        top = tk.Frame(card, bg=COLORS["card"], padx=13, pady=10)
        top.pack(fill="x")
        tk.Label(top, text=title, bg=COLORS["card"], fg=COLORS["ink"],
                 font=("Segoe UI", 11, "bold")).pack(anchor="w")
        tk.Label(top, text=subtitle, bg=COLORS["card"], fg=COLORS["muted"],
                 font=("Segoe UI", 8)).pack(anchor="w")
        image = tk.Label(card, text="Abre una imagen para comenzar", bg="#EAF0EE",
                         fg=COLORS["muted"], font=("Segoe UI", 9),
                         width=34, height=14, compound="center")
        image.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        return card, image

    def _make_workspace(self):
        """Construye la barra de acciones, los tres visores y los controles deslizantes."""
        bar = tk.Frame(self.work_tab, bg=COLORS["bg"])
        bar.pack(fill="x", pady=(6, 13))
        tk.Label(bar, text="Observa la imagen, su espectro y el resultado",
                 bg=COLORS["bg"], fg=COLORS["ink"],
                 font=("Segoe UI", 16, "bold")).pack(side="left")

        self.example_var = tk.StringVar(value="Escena geométrica")
        self.example_picker = ttk.Combobox(
            bar, textvariable=self.example_var,
            values=[*EXAMPLES.keys(), "Imagen propia"], state="readonly", width=20
        )
        self.example_picker.pack(side="left", padx=12)
        self.example_picker.bind("<<ComboboxSelected>>", self._example_selected)

        self._button(bar, "Abrir imagen…", self.choose_image).pack(side="right", padx=(8, 0))
        self.save_button = self._button(bar, "Guardar resultado", self.save_image)
        self.save_button.pack(side="right", padx=8)
        self.run_button = self._button(bar, "Restaurar con FFT", self.process, primary=True)
        self.run_button.pack(side="right")

        # Cuadrícula de 3 paneles: entrada, espectro y salida restaurada
        grid = tk.Frame(self.work_tab, bg=COLORS["bg"])
        grid.pack(fill="both", expand=True)
        for i in range(3):
            grid.columnconfigure(i, weight=1, uniform="panels")
        grid.rowconfigure(0, weight=1)

        self.card_original, self.view_original = self._card(grid, "01  Imagen borrosa", "Entrada completa antes del filtro")
        self.card_spectrum, self.view_spectrum = self._card(grid, "02  Espectro FFT", "Frecuencias bajas al centro")
        self.card_result, self.view_result = self._card(grid, "03  Resultado", "Estimación después del filtrado")

        self.card_original.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        self.card_spectrum.grid(row=0, column=1, sticky="nsew", padx=7)
        self.card_result.grid(row=0, column=2, sticky="nsew", padx=(7, 0))

        for view in (self.view_original, self.view_spectrum, self.view_result):
            view.bind("<Configure>", self._resize_views, add="+")

        # Panel inferior de parámetros (sigma y K)
        controls = tk.Frame(self.work_tab, bg=COLORS["card"], highlightbackground=COLORS["line"], highlightthickness=1)
        controls.pack(fill="x", pady=(13, 2))
        tk.Label(controls, text="AJUSTES DEL FILTRO", bg=COLORS["card"], fg=COLORS["green"],
                 font=("Consolas", 9, "bold")).grid(row=0, column=0, padx=15, pady=(10, 3), sticky="w")

        self.sigma = tk.DoubleVar(value=2.4)
        self.k_value = tk.DoubleVar(value=0.012)
        self.sigma_label = tk.StringVar(value="2.40 px")
        self.k_label = tk.StringVar(value="0.0120")

        tk.Label(controls, text="Desenfoque supuesto (σ)", bg=COLORS["card"], fg=COLORS["ink"],
                 font=("Segoe UI", 9, "bold")).grid(row=1, column=0, padx=15, pady=(2, 10), sticky="w")
        ttk.Scale(controls, from_=0.5, to=6.0, variable=self.sigma,
                  command=self._schedule_process).grid(row=1, column=1, sticky="ew", padx=12)
        tk.Label(controls, textvariable=self.sigma_label, bg=COLORS["card"], fg=COLORS["green"],
                 font=("Consolas", 9, "bold"), width=9).grid(row=1, column=2, padx=(0, 8))

        tk.Label(controls, text="Regularización (K)", bg=COLORS["card"], fg=COLORS["ink"],
                 font=("Segoe UI", 9, "bold")).grid(row=1, column=3, padx=12, sticky="w")
        # Rango desde 0.0001 para soportar el ejemplo de textura fina sin recortarlo
        ttk.Scale(controls, from_=0.0001, to=0.08, variable=self.k_value,
                  command=self._schedule_process).grid(row=1, column=4, sticky="ew", padx=12)
        tk.Label(controls, textvariable=self.k_label, bg=COLORS["card"], fg=COLORS["green"],
                 font=("Consolas", 9, "bold"), width=9).grid(row=1, column=5, padx=(0, 15))

        controls.columnconfigure(1, weight=1)
        controls.columnconfigure(4, weight=1)

        tk.Label(controls, text="σ modela cuánto desenfoque se compensa. K limita la amplificación de ruido.",
                 bg=COLORS["card"], fg=COLORS["muted"], font=("Segoe UI", 8)).grid(
                     row=2, column=0, columnspan=6, padx=15, pady=(0, 10), sticky="w")

        self.metric_var = tk.StringVar(value="Elige un ejemplo o abre una imagen propia.")
        tk.Label(controls, textvariable=self.metric_var, bg=COLORS["card"], fg=COLORS["green"],
                 font=("Segoe UI", 9, "bold")).grid(
                     row=3, column=0, columnspan=6, padx=15, pady=(0, 10), sticky="w")

    def _make_statusbar(self):
        """Crea la barra de estado inferior."""
        self.status = tk.StringVar(value="Listo · Se carga una imagen de ejemplo al iniciar.")
        bar = tk.Frame(self, bg=COLORS["dark"], padx=20, pady=8)
        bar.pack(fill="x", side="bottom")
        tk.Label(bar, textvariable=self.status, bg=COLORS["dark"], fg="#D1E7DF",
                 font=("Segoe UI", 8)).pack(anchor="w")

    def choose_image(self):
        """Abre el explorador de archivos para cargar una imagen externa."""
        path = filedialog.askopenfilename(title="Elige una imagen", filetypes=[
            ("Imágenes", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("Todos los archivos", "*.*")])
        if path:
            self.example_var.set("Imagen propia")
            self.load_image(Path(path))

    def _example_selected(self, _event=None):
        """Manejador al seleccionar un caso del menú desplegable."""
        self.load_example()

    def load_example(self):
        """Carga una de las escenas de prueba junto con sus parámetros iniciales y referencia."""
        name = self.example_var.get()
        if name not in EXAMPLES:
            return
        input_path, reference_path, sigma, regularization = EXAMPLES[name]
        if not input_path.exists() or not reference_path.exists():
            messagebox.showerror("Falta un archivo", f"No se encontró el ejemplo «{name}» en Datos.")
            return
        self.sigma.set(sigma)
        self.k_value.set(regularization)
        self.sigma_label.set(f"{sigma:.2f} px")
        self.k_label.set(f"{regularization:.4f}")
        self.load_image(input_path, reference_path=reference_path)

    def load_image(self, path, quiet=False, reference_path=None):
        """Carga en memoria la imagen de entrada, calcula su espectro y dispara el filtrado."""
        try:
            image = Image.open(path)
            image.load()
            self.original = image.copy()
            self.reference = Image.open(reference_path).convert("L") if reference_path else None
            if self.reference is not None:
                self.reference.load()
            self.input_path = Path(path)
            self.restored = None

            self._show(self.view_original, self.original)
            self._show(self.view_spectrum, spectrum_preview(self.original))
            self._show(self.view_result, None)

            self.status.set(f"Imagen cargada · {self.input_path.name} · {image.width} × {image.height} px · escala de grises para el cálculo.")
            self.metric_var.set("Referencia de ejemplo disponible." if self.reference is not None
                                else "Imagen propia: no hay referencia para calcular PSNR.")
            self.process()
        except Exception as exc:
            if not quiet:
                messagebox.showerror("No se pudo abrir la imagen", str(exc))
            self.status.set("No se pudo cargar la imagen.")

    def _show(self, widget, image):
        """Escala y renderiza una imagen dentro de su tarjeta sin recortar los bordes."""
        if image is None:
            widget._source_image = None
            widget.configure(image="", text="Ajusta los controles o pulsa Restaurar con FFT")
            widget.image = None
            return
        widget._source_image = image.copy()
        width = max(80, widget.winfo_width() - 20)
        height = max(80, widget.winfo_height() - 20)
        # Mantiene la imagen completa visible dentro de la tarjeta sin recortar bordes.
        if width <= 100 or height <= 100:
            width, height = 350, 250
        preview = widget._source_image.copy()
        preview.thumbnail((width, height), Image.Resampling.LANCZOS)
        if preview.mode not in ("RGB", "RGBA"):
            preview = preview.convert("RGB")
        photo = ImageTk.PhotoImage(preview)
        widget.configure(image=photo, text="")
        widget.image = photo
        self._photos.append(photo)
        if len(self._photos) > 12:
            self._photos = self._photos[-6:]

    def _resize_views(self, _event=None):
        """Reajusta las tres vistas previas cuando cambia el tamaño de la ventana."""
        for view in (self.view_original, self.view_spectrum, self.view_result):
            source = getattr(view, "_source_image", None)
            if source is not None:
                self._show(view, source)

    def _schedule_process(self, _value=None):
        """Programa la actualización del filtrado tras mover los deslizadores (debounce de 250 ms)."""
        self.sigma_label.set(f"{self.sigma.get():.2f} px")
        self.k_label.set(f"{self.k_value.get():.4f}")
        if self.original is not None:
            if self._refresh_job:
                self.after_cancel(self._refresh_job)
            self._refresh_job = self.after(250, self.process)

    def process(self):
        """Ejecuta la restauración FFT y actualiza la métrica PSNR si existe referencia."""
        if self.original is None:
            return
        self._refresh_job = None
        try:
            self.restored = restore_fft(self.original, self.sigma.get(), self.k_value.get())
            self._show(self.view_result, self.restored)
            status = f"Listo · σ = {self.sigma.get():.2f} px · K = {self.k_value.get():.4f} · salida en escala de grises."

            if self.reference is not None and self.reference.size == self.restored.size:
                reference = np.asarray(self.reference, dtype=np.float64)
                before = np.asarray(self.original.convert("L").resize(self.reference.size), dtype=np.float64)
                after = np.asarray(self.restored, dtype=np.float64)

                def psnr(a, b):
                    mse = float(np.mean((a - b) ** 2))
                    return float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)

                before_score, after_score = psnr(reference, before), psnr(reference, after)
                delta = after_score - before_score
                self.metric_var.set(f"PSNR frente a referencia: {before_score:.3f} → {after_score:.3f} dB ({delta:+.3f} dB). Solo para este ejemplo.")
            else:
                self.metric_var.set("Imagen propia: compara visualmente; no hay referencia para calcular PSNR.")
            self.status.set(status)
        except Exception as exc:
            messagebox.showerror("No se pudo restaurar la imagen", str(exc))

    def save_image(self):
        """Exporta la imagen restaurada a disco en formato PNG o JPEG."""
        if self.restored is None:
            return
        path = filedialog.asksaveasfilename(title="Guardar imagen restaurada",
            defaultextension=".png", initialfile="imagen_restaurada_fft.png",
            filetypes=[("Imagen PNG", "*.png"), ("Imagen JPEG", "*.jpg")])
        if path:
            try:
                self.restored.save(path)
                self.status.set(f"Resultado guardado · {Path(path).name}")
            except Exception as exc:
                messagebox.showerror("No se pudo guardar", str(exc))


if __name__ == "__main__":
    FFTExplorer().mainloop()
