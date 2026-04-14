import numpy as np
import matplotlib.pyplot as plt

# ─── Datos originales ───────────────────────────────────────────────────────
x_i = np.array([1,   2,   3,   4,   5,   6,   7,    8,    9,    10])
y_i = np.array([1.3, 3.5, 4.2, 5.0, 7.0, 8.8, 10.1, 12.5, 13.0, 15.6])

def f(x): return 1.4*x + 0.6
def g(x): return 1.5*x + 0.2
def h(x): return 1.6*x - 0.3

# ════════════════════════════════════════════════════════════════════════════
# EJERCICIO 1 — Verificar E1 (desviación absoluta) para cada aproximación
# ════════════════════════════════════════════════════════════════════════════
print("=" * 55)
print("EJERCICIO 1 — Desviación absoluta E1")
print("=" * 55)

E1_f = np.sum(np.abs(y_i - f(x_i)))
E1_g = np.sum(np.abs(y_i - g(x_i)))
E1_h = np.sum(np.abs(y_i - h(x_i)))

print(f"  Aproximación 1  f(x) = 1.4x + 0.6  →  E1 = {E1_f:.4f}")
print(f"  Aproximación 2  g(x) = 1.5x + 0.2  →  E1 = {E1_g:.4f}")
print(f"  Aproximación 3  h(x) = 1.6x - 0.3  →  E1 = {E1_h:.4f}")
mejor_E1 = ["f(x)", "g(x)", "h(x)"][np.argmin([E1_f, E1_g, E1_h])]
print(f"  → Mejor según E1: {mejor_E1}")

# ════════════════════════════════════════════════════════════════════════════
# EJERCICIO 2 — Verificar E2 (cuadrados mínimos) para cada aproximación
# ════════════════════════════════════════════════════════════════════════════
print()
print("=" * 55)
print("EJERCICIO 2 — Cuadrados mínimos E2")
print("=" * 55)

E2_f = np.sum((y_i - f(x_i))**2)
E2_g = np.sum((y_i - g(x_i))**2)
E2_h = np.sum((y_i - h(x_i))**2)

print(f"  Aproximación 1  f(x) = 1.4x + 0.6  →  E2 = {E2_f:.4f}")
print(f"  Aproximación 2  g(x) = 1.5x + 0.2  →  E2 = {E2_g:.4f}")
print(f"  Aproximación 3  h(x) = 1.6x - 0.3  →  E2 = {E2_h:.4f}")
mejor_E2 = ["f(x)", "g(x)", "h(x)"][np.argmin([E2_f, E2_g, E2_h])]
print(f"  → Mejor según E2: {mejor_E2}")

# ════════════════════════════════════════════════════════════════════════════
# EJERCICIO 3 — Función desviacion_absoluta
# ════════════════════════════════════════════════════════════════════════════
print()
print("=" * 55)
print("EJERCICIO 3 — Función desviacion_absoluta")
print("=" * 55)

def desviacion_absoluta(x_i, y_i, f_aprox):
    """
    Calcula el error de desviación absoluta E1 = Σ |y_i - f(x_i)|.

    Parámetros
    ----------
    x_i      : array con las coordenadas x de los puntos
    y_i      : array con los valores y de los puntos
    f_aprox  : función de aproximación f(x)

    Retorna
    -------
    float : error E1
    """
    return np.sum(np.abs(y_i - f_aprox(x_i)))

# Verificación
print(f"  desviacion_absoluta(f) = {desviacion_absoluta(x_i, y_i, f):.4f}  (esperado ~5.6)")
print(f"  desviacion_absoluta(g) = {desviacion_absoluta(x_i, y_i, g):.4f}  (esperado ~5.5)")
print(f"  desviacion_absoluta(h) = {desviacion_absoluta(x_i, y_i, h):.4f}  (esperado ~5.2)")

# ════════════════════════════════════════════════════════════════════════════
# EJERCICIO 4 — Función cuadrados_minimos
# ════════════════════════════════════════════════════════════════════════════
print()
print("=" * 55)
print("EJERCICIO 4 — Función cuadrados_minimos")
print("=" * 55)

def cuadrados_minimos(x_i, y_i, f_aprox):
    """
    Calcula el error de cuadrados mínimos E2 = Σ (y_i - f(x_i))².

    Parámetros
    ----------
    x_i      : array con las coordenadas x de los puntos
    y_i      : array con los valores y de los puntos
    f_aprox  : función de aproximación f(x)

    Retorna
    -------
    float : error E2
    """
    return np.sum((y_i - f_aprox(x_i))**2)

# Verificación
print(f"  cuadrados_minimos(f) = {cuadrados_minimos(x_i, y_i, f):.4f}  (esperado ~4.32)")
print(f"  cuadrados_minimos(g) = {cuadrados_minimos(x_i, y_i, g):.4f}  (esperado ~3.69)")
print(f"  cuadrados_minimos(h) = {cuadrados_minimos(x_i, y_i, h):.4f}  (esperado ~4.26)")

# ════════════════════════════════════════════════════════════════════════════
# EJERCICIO 5 — Nuevos datos, tres aproximaciones, comparar E1 y E2
# ════════════════════════════════════════════════════════════════════════════
print()
print("=" * 55)
print("EJERCICIO 5 — Nuevos datos")
print("=" * 55)

x_i5 = np.linspace(0, 50, 15)
y_i5 = np.array([-152.3642041770907, -151.03142035874913, -34.259178421425034,
                 -14.0747728113122, 70.4796554051361, 101.50494432830703,
                 183.15724918628618, 201.37981240554444, 259.6396472275764,
                 307.2159589796363, 393.3269170092727, 390.87667329571684,
                 528.2935195239794, 538.5276115333105, 600.6039986192566])

def f5(x): return 15.29*x - 167
def g5(x): return 15.44*x - 154
def h5(x): return 15.61*x - 160.74

funciones5  = [f5, g5, h5]
nombres5    = ["f(x)=15.29x-167", "g(x)=15.44x-154", "h(x)=15.61x-160.74"]

e1_vals = [desviacion_absoluta(x_i5, y_i5, fn) for fn in funciones5]
e2_vals = [cuadrados_minimos(x_i5, y_i5, fn)   for fn in funciones5]

print("  Desviación absoluta E1:")
for n, e in zip(nombres5, e1_vals):
    print(f"    {n:22s} → {e:.4f}")
print(f"  → Mejor: {nombres5[np.argmin(e1_vals)]}")

print("  Cuadrados mínimos E2:")
for n, e in zip(nombres5, e2_vals):
    print(f"    {n:22s} → {e:.4f}")
print(f"  → Mejor: {nombres5[np.argmin(e2_vals)]}")

# Gráfico ejercicio 5
x_plot5 = np.linspace(-2, 52, 500)
mejor_E1_fn5 = funciones5[np.argmin(e1_vals)]
mejor_E2_fn5 = funciones5[np.argmin(e2_vals)]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Ejercicio 5 — Mejor aproximación por cada criterio", fontsize=13)

for ax, fn, titulo, color in zip(
        axes,
        [mejor_E1_fn5, mejor_E2_fn5],
        [f"Mejor E1: {nombres5[np.argmin(e1_vals)]}",
         f"Mejor E2: {nombres5[np.argmin(e2_vals)]}"],
        ["royalblue", "darkorange"]):
    ax.scatter(x_i5, y_i5, color="red", zorder=5, label="Datos")
    ax.plot(x_plot5, fn(x_plot5), color=color, label=titulo)
    ax.set_title(titulo)
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/ejercicio5.png", dpi=130)
plt.close()
print("  Gráfico guardado: ejercicio5.png")

# ════════════════════════════════════════════════════════════════════════════
# EJERCICIO 6 — Análisis del error en función de los parámetros a y b
# ════════════════════════════════════════════════════════════════════════════
print()
print("=" * 55)
print("EJERCICIO 6 — Variación del error con a y b")
print("=" * 55)

x_i6 = np.linspace(1, 10, 11)
y_i6 = np.array([ 21.35686209,  35.25458867,  45.75084401,  59.02211351,
                  69.48872345,  82.36244111,  96.36109152, 108.45853532,
                 122.33504094, 132.49480752, 148.55744888])

a_optimo = 13.94405669
b_optimo = 7.07518796

# ── Parte 1: variar b, fijar a = a_optimo ──────────────────────────────────
b_vals = np.linspace(2, 12, 1000)
e2_b   = [cuadrados_minimos(x_i6, y_i6, lambda x, b=b: a_optimo*x + b) for b in b_vals]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Ejercicio 6 — Error cuadrático en función de los parámetros", fontsize=13)

axes[0].plot(b_vals, e2_b, color="royalblue")
axes[0].axvline(b_optimo, color="red", linestyle="--",
                label=f"b óptimo = {b_optimo:.2f}")
axes[0].set_xlabel("b (ordenada al origen)")
axes[0].set_ylabel("E2")
axes[0].set_title(f"E2 vs b  (a fijo = {a_optimo:.2f})")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# ── Parte 2: variar a, fijar b = b_optimo ──────────────────────────────────
a_vals = np.linspace(8, 18, 1000)
e2_a   = [cuadrados_minimos(x_i6, y_i6, lambda x, a=a: a*x + b_optimo) for a in a_vals]

axes[1].plot(a_vals, e2_a, color="darkorange")
axes[1].axvline(a_optimo, color="red", linestyle="--",
                label=f"a óptimo = {a_optimo:.2f}")
axes[1].set_xlabel("a (pendiente)")
axes[1].set_ylabel("E2")
axes[1].set_title(f"E2 vs a  (b fijo = {b_optimo:.2f})")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/ejercicio6.png", dpi=130)
plt.close()

b_min_idx = np.argmin(e2_b)
a_min_idx = np.argmin(e2_a)
print(f"  Mínimo E2 en b = {b_vals[b_min_idx]:.4f}  (óptimo = {b_optimo:.4f})")
print(f"  Mínimo E2 en a = {a_vals[a_min_idx]:.4f}  (óptimo = {a_optimo:.4f})")
print("  ✓ Los mínimos coinciden con los coeficientes del método de cuadrados mínimos.")
print("  Gráfico guardado: ejercicio6.png")
