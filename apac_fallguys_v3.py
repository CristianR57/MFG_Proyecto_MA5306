# apac_fallguys_v3.py
# MFG estocástico "Fall Guys" resuelto con APAC-Net.
# Un generador G (densidad) y una función de valor phi (control) juegan un problema minimax.
# Los muros, el pilar y los martillos son costos en f: las redes aprenden a evitarlos.
#
# Sistema MFG (horizonte temporal T = 1, convención de minimización):
#   HJB : -d_t phi - nu Lap phi + H(x, grad phi) = f(x, rho, t),   phi(x, T) = g(x)
#   FP  :  d_t rho - nu Lap rho - div(rho grad_p H(x, grad phi)) = 0,   rho(x, 0) = rho_0
# Punto silla:  inf_rho sup_phi  E_{rho_0}[phi(.,0)] + int int (d_t phi + nu Lap phi - H) rho + int F(rho_t) dt
import os
import json
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

SEED = int(os.environ.get("SEED", "0")) # Semilla fija para reproducibilidad
torch.manual_seed(SEED)
# DEVICE=cpu / DEVICE=cuda 
device = torch.device(os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
if os.environ.get("THREADS"):
    torch.set_num_threads(int(os.environ["THREADS"]))
if device.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True     
    torch.backends.cudnn.allow_tf32 = True

# Muro: caja (x0, x1, y0, y1), con un 5º valor opcional que multiplica la penalización de empuje.
# Martillo: (x, y_medio, amplitud, frecuencia, t0), con y(t) = y_medio + amp sin(2 pi freq (t - t0)).

COURSES = {
    # Una isla central obliga a elegir carril; una puerta angosta antes de la meta vuelve a juntar la multitud.
    # La velocidad se ajusta para que cruzar al carril lejano no alcance a llegar a tiempo.
    "the_fork": dict(
        symmetric=True,
        start=(-3.2, 0.0), start_std=(0.25, 0.9), goal=(3.6, 0.0), speed=7.8, effort=0.25, draw_t=0.3, wd_g=0.0,
        boxes=[(-1.2, 0.2, -0.6, 0.6, 2.0),                     # Isla central
               (-1.2, 0.2, 2.0, 9.0), (-1.2, 0.2, -9.0, -2.0),  # Muros exteriores de los carriles
               (1.6, 1.9, 0.55, 9.0), (1.6, 1.9, -9.0, -0.55)], # Puerta final, gap |y| < 0.55
        hammers=[]),
    
    # La misma pista con un martillo por carril, en antifase.
    "the_fork_hammers": dict(
        symmetric=True,
        start=(-3.2, 0.0), start_std=(0.25, 0.9), goal=(3.6, 0.0), speed=8.0, effort=0.35, draw_t=0.34, T=1.3, wd_g=0.0,
        boxes=[(-1.2, 0.2, -0.7, 0.7, 2.0), (-1.2, 0.2, 2.0, 9.0), (-1.2, 0.2, -9.0, -2.0),
               (1.6, 1.9, 0.55, 9.0), (1.6, 1.9, -9.0, -0.55)],
        # Amplitud 0.35: el borde del martillo apenas toca la isla y el muro, sin atrapar agentes.
        hammers=[(-0.5, 1.35, 0.35, 1.5, 0.30), (-0.5, -1.35, -0.35, 1.5, 0.30)], hammer_r=0.3),

    # Un muro con una abertura: cuello de botella clásico.
    "one_gap": dict(
        symmetric=True,
        start=(-3.0, 0.0), start_std=(0.25, 0.9), goal=(3.0, 0.0), speed=8.0, effort=0.3, draw_t=0.5, wd_g=0.0,
        boxes=[(-0.15, 0.15, 0.3, 9.0), (-0.15, 0.15, -9.0, -0.3)],
        hammers=[]),

    # La misma abertura con un pilar delante: ¿reduce el atasco el equilibrio de campo medio?
    # (El 5º valor 2.0 duplica la penalización de empuje dentro del pilar.)
    "one_gap_pillar": dict(
        symmetric=True,
        start=(-3.0, 0.0), start_std=(0.25, 0.9), goal=(3.0, 0.0), speed=8.0, effort=0.3, draw_t=0.5, wd_g=0.0,
        boxes=[(-0.15, 0.15, 0.3, 9.0), (-0.15, 0.15, -9.0, -0.3),
               (-0.15 - 0.5 - 0.4, -0.15 - 0.5, -0.2, 0.2, 2.0)],   # pillar: x in [-1.05, -0.65], |y| < 0.2
        hammers=[]),

    # Pista anterior: dos carriles laterales, un martillo central y una puerta final.
    "hammer_gates": dict(
        start=(-3.0, 0.0), start_std=(0.25, 0.9), goal=(3.5, 0.0), speed=8.0, effort=0.25, draw_t=0.4,
        boxes=[(-1.65, -1.35, 1.9, 9.0), (-1.65, -1.35, -9.0, -1.9), (-1.65, -1.35, -0.6, 0.6),
               (1.35, 1.65, 0.5, 9.0), (1.35, 1.65, -9.0, -0.5)],
        hammers=[(0.0, 0.0, 1.2, 1.0, 0.4)], hammer_r=0.55, wd_g=0.0),
}
COURSE = os.environ.get("COURSE", "the_fork") # variable de entorno para elegir la pista.
C = COURSES[COURSE]

# DIM >= 2 resuelve el mismo juego en más dimensiones: obstáculos, meta y costos solo actúan en (x1, x2); las demás coordenadas difunden y las redes deben ignorarlas.
DIM = int(os.environ.get("DIM", "2"))
T, NU = C.get("T", 1.0), 0.05 # horizonte y ruido

# Hamiltoniano: "quadratic" (costo de esfuerzo cuadrático), "speed_limit" (el del repo: cualquier velocidad hasta c es gratis), "capped" y "soft_cap" (velocidad máxima).
HAM = "soft_cap"

# La velocidad máxima evita que un paso de la SDE atraviese un muro.
EFFORT = C.get("effort", 0.3)           # lambda en L(v)
VMAX = C.get("vmax", 1.5 * C["speed"])  # velocidad máxima (50% sobre la de crucero)
TAIL = 10.0 # soft_cap

# Con tope duro H crece solo linealmente y el problema de phi deja de estar acotado (divergencia).
# El tope suave mantiene H superlineal y el problema bien planteado.
SPEED, EPS_H = C["speed"], 0.3  
START, START_STD = C["start"], C["start_std"]
GOAL, FINISH_R = C["goal"], 0.75
GOAL_ZONE_R = 0.5  # Dentro de este radio el costo de meta es cuadrático: los agentes se detienen suavemente
W_GOAL = 2.0       # Pendiente del costo terminal

# ----- Obstáculos: todos son costos en f, de los que aprenden phi y G -----
# Estar dentro de un muro o martillo cuesta W_IN por unidad de tiempo (muy alto); cerca de un muro hay un
# costo suave W_SKIRT, y cerca de un martillo uno más fuerte (W_HAMMER). Nada se enmascara.
# Tres ajustes evitan que los agentes atraviesen o reboten en los muros:
#   a. phi incluye un término explícito dentro de los obstáculos (pendiente aprendible por profundidad);
#   b. en la cara de un muro phi no puede empujar hacia adentro (LAMBDA_FACE);
#   c. la población paga por masa dentro de obstáculos (push_out) y por saltar muros (tunnel_cost).

XL, YL = (-4.0, 4.5), (-3.0, 3.0)   # the map 
W_IN = C.get("w_in", 2000.0)        # costo por tiempo dentro de un obstáculo
W_SKIRT, R_SKIRT = 30.0, 0.2        # costo cerca de un muro, decae hasta R_SKIRT

W_PUSH, W_OFF = 750.0, 1000.0       # solo población: costo de masa dentro de un obstáculo (push_out)
LAMBDA_FACE, N_FACE = 5.0, 256      # condición en la cara del muro: peso y puntos por paso
IN_WEIGHT = 50.0                    # reduce el peso del residuo HJB dentro de obstáculos

NEAR_WALL, NEAR_R = 0.3, 0.3        # fracción de puntos de exploración cerca de muros y su distancia
SWEEP_H, SWEEP_PTS = 0.02, 4        # tramo de G probado contra túneles, y número de puntos de prueba
W_FLOW = 0.5                        # peso de la consistencia de G con Fokker-Planck (sus caminos siguen v*)

SHARP, W_HAMMER, DEPTH_GAIN = 15.0, C.get("w_hammer", 150.0), 5.0   # parámetros del costo cerca de un martillo
HAMMER_R = C.get("hammer_r", 0.4)   # radio del martillo (disco sólido)
WALL_MARGIN = 0.08                  
W_CONG = 3.0                        # congestión de largo alcance
W_PS, PS_R = 10.0, 0.15             # espacio personal (corto alcance)
W_RUSH = 1.0                        # impaciencia: costo proporcional a la distancia a la meta
LAMBDA_HJB = 1.0                    # peso del error HJB
LAMBDA_EXPLORE = 0.5                # peso del residuo HJB en puntos de exploración
REFLECT = False                     # False: solo phi mantiene a los agentes fuera de obstáculos; True añade reflexión

# Calentamiento: antes del juego, G se ajusta a "todos corren recto manteniendo su altura".
WARMUP_ITERS = 2000
WARM_START = "straight"             # "straight" o "stop" (esperar frente al primer obstáculo)

MIRROR = C.get("mirror", False)
FLIP = torch.ones(DIM, device=device)
FLIP[1] = -1.0                                    # reflexión R: (x1, x2, ...) -> (x1, -x2, ...)
G_CUTS = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)   # niveles de altura inicial donde G puede partir la multitud
N_PARTNERS = 16          

# Configuración de entrenamiento APAC-Net
BATCH, WIDTH, HH = int(os.environ.get("BATCH", "1024")), 100, 0.5   
ITERS = int(os.environ.get("ITERS", C.get("iters", 25000)))  # iteraciones de entrenamiento

LR_PHI, LR_G, BETAS = 4e-4, 1e-4, (0.5, 0.9)
LR_DECAY = True  # decaimiento lineal en el último 30%
WD_PHI = 1e-4                            
WD_G = C.get("wd_g", 1e-4)  
           
OUT_DIR = f"out_{COURSE}" + (f"_d{DIM}" if DIM != 2 else "") + (f"_seed{SEED}" if SEED else "") # carpeta por pista y semilla
CKPT = os.path.join(OUT_DIR, "model.pt")  
os.makedirs(OUT_DIR, exist_ok=True)

def pad(v, fill):
    """Extend a 2D vector with `fill` in the extra (DIM - 2) coordinates."""
    return torch.tensor(list(v) + [fill] * (DIM - 2), dtype=torch.float32, device=device)

MU0, STD0 = pad(START, 0.0), pad(START_STD, 0.3)
GOAL_T = torch.tensor(GOAL, device=device)

# Neural Networks 
class ResNet(nn.Module):
    """Red residual del repo: tres capas ocultas de ancho 100, con el tiempo centrado en 0."""
    def __init__(self, d_out, act, d_in=DIM):
        super().__init__()
        self.lin1 = nn.Linear(d_in + 1, WIDTH)
        self.lin2, self.lin3 = nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, WIDTH)
        self.linlast = nn.Linear(WIDTH, d_out)
        self.act = act

    def forward(self, x, t):
        s = self.act(self.lin1(torch.cat([t - T / 2, x], dim=1)))  # tiempo centrado en 0
        s = self.act(s + HH * self.lin2(s))
        s = self.act(s + HH * self.lin3(s))
        return self.linlast(s)

class Generator(nn.Module):
    """G(z, t) = (1 - t/T) z + (t/T) N(z, t): empuja rho_0 hacia rho_t y conserva la masa.
    Solo se exige G(., t)#rho_0 = rho(., t) para cada t por separado, así que t -> G(z, t) no es una trayectoria;
    se añade que ese camino no atraviese muros (tunnel_cost) y se agregan entradas escalón para que G pueda partir la multitud alrededor de un obstáculo."""
    def __init__(self):
        super().__init__()
        self.N = ResNet(DIM, torch.relu, d_in=DIM + len(G_CUTS))  # generador del repo más las entradas escalón
        self.cuts = torch.tensor([G_CUTS], device=device)

    def net(self, z, t):
        z_normalised = (z - MU0) / STD0  # normaliza el ruido antes de la red
        steps = (z_normalised[:, 1:2] > self.cuts).float() 
        return (1 - t / T) * z + (t / T) * self.N(torch.cat([z_normalised, steps], 1), t)

    def forward(self, z, t):
        if not MIRROR:
            return self.net(z, t)

        # Semiplano: la red solo ve la mitad superior; los agentes de abajo se reflejan, se mueven y se reflejan de vuelta.
        S = torch.where(z[:, 1:2] < 0, FLIP, torch.ones_like(FLIP))  
        return S * self.net(S * z, t)

def g(x):
    """Costo terminal: distancia Huber a la meta (lineal lejos, cuadrática cerca)."""
    d = torch.sqrt(((x[:, :2] - GOAL_T) ** 2).sum(1, keepdim=True) + 1e-8)
    r = GOAL_ZONE_R
    return W_GOAL * torch.where(d < r, d ** 2 / (2 * r), d - r / 2)

class Phi(nn.Module):
    """phi(x, t) = (1 - t/T) N(x, t) + (t/T) g(x) + a * profundidad_en_obstáculo(x, t).
    Los dos primeros términos son el ansatz del repo (g incluido); el tercero es un término explícito dentro de obstáculos, con pendiente a = H^-1(W_IN) como valor inicial y aprendible después.
    Fuera de obstáculos es cero, así que phi(x, T) = g(x) se mantiene."""
    def __init__(self):
        super().__init__()
        self.N = ResNet(1, torch.tanh)
        lo, hi = 0.0, 1.0e4                      
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            e1 = torch.zeros(1, DIM, device=device)
            e1[0, 0] = mid
            lo, hi = (mid, hi) if ham(e1).item() < W_IN else (lo, mid)
        self.A0 = lo
        self.log_a = nn.Parameter(torch.zeros(1))

    def base(self, x, t):
        n = self.N(x, t)
        if MIRROR:                              
            n = 0.5 * (n + self.N(FLIP * x, t))
        return (1 - t / T) * n + (t / T) * g(x)

    def slope(self):
        return self.A0 * torch.exp(self.log_a)

    def forward(self, x, t):
        return self.base(x, t) + self.slope() * inside_depth(x, t)

# Hamiltoniano
def ham(p):
    """Hamiltoniano: quadratic, soft_cap, capped (velocidad máxima) o speed_limit (del repo)."""
    if HAM == "quadratic":
        return (p ** 2).sum(1, keepdim=True) / (2 * EFFORT)
    if HAM == "soft_cap":
        # Cuadrático hasta VMAX; sobre ese tope la velocidad extra cuesta TAIL veces más.
        n = torch.sqrt((p ** 2).sum(1, keepdim=True) + 1e-12)
        pc = EFFORT * VMAX
        over = torch.relu(n - pc)
        return torch.where(n <= pc, n ** 2 / (2 * EFFORT),
                           pc ** 2 / (2 * EFFORT) + VMAX * over + over ** 2 / (2 * TAIL * EFFORT))
    if HAM == "capped":
        n = torch.sqrt((p ** 2).sum(1, keepdim=True) + 1e-12)
        pc = EFFORT * VMAX                                   
        return torch.where(n <= pc, n ** 2 / (2 * EFFORT), VMAX * n - EFFORT * VMAX ** 2 / 2)
    return SPEED * (torch.sqrt((p ** 2).sum(1, keepdim=True) + EPS_H ** 2) - EPS_H)

def velocity(p):
    """Optimal feedback v* = -grad_p H(grad phi): -grad phi / effort (quadratic), or top speed c in the
    direction of steepest descent of phi (speed_limit)."""
    if HAM == "quadratic":
        return -p / EFFORT
    if HAM == "soft_cap":                                   
        n = torch.sqrt((p ** 2).sum(1, keepdim=True) + 1e-12)
        speed = torch.where(n <= EFFORT * VMAX, n / EFFORT, VMAX + (n - EFFORT * VMAX) / (TAIL * EFFORT))
        return -p / n * speed
    if HAM == "capped":
        n = torch.sqrt((p ** 2).sum(1, keepdim=True) + 1e-12)
        return -p / EFFORT * torch.clamp(EFFORT * VMAX / n, max=1.0)
    return -SPEED * p / torch.sqrt((p ** 2).sum(1, keepdim=True) + EPS_H ** 2)

BOXES = torch.tensor([b[:4] for b in C["boxes"]], device=device)  # (n_boxes, 4): x0, x1, y0, y1

def box_depths(x):
    """Signed depth inside every box: distance to the nearest edge (positive inside), shape (B, n_boxes)."""
    X, Y = x[:, 0:1], x[:, 1:2]                                   # todas las cajas a la vez
    return torch.minimum(torch.minimum(X - BOXES[:, 0], BOXES[:, 1] - X), torch.minimum(Y - BOXES[:, 2], BOXES[:, 3] - Y))

def inside_depth(x, t):
    """Profundidad dentro de un obstáculo (muro o martillo); 0 fuera. Es la forma del término explícito de phi."""
    d = torch.relu(box_depths(x)).sum(1, keepdim=True)
    if C["hammers"]:
        d = d + torch.relu(HAMMER_R - hammer_dist(x, t)).sum(0)
    return d

def inside_depth_derivs(x, t):
    """Gradiente en x y derivada en t de inside_depth (los martillos se mueven)."""
    xd, td = x.detach().requires_grad_(True), t.detach().requires_grad_(True)
    gx, gt = torch.autograd.grad(inside_depth(xd, td).sum(), (xd, td), allow_unused=True)
    return gx, (torch.zeros_like(td) if gt is None else gt)

def inside_any(x, t):
    """1.0 si el punto está dentro de un muro o martillo, 0.0 si no."""
    return (obstacle_depth(x, t) > 0).float()

def in_box(x):
    """1.0 si el punto está dentro de una caja, 0.0 si no."""
    return (box_depths(x) > 0).any(1, keepdim=True).float()

def walls(x):
    """Costo de muros en f: W_IN dentro de una caja y un borde suave (skirt) cerca de sus caras."""
    skirt = W_SKIRT * (torch.relu(1 + box_depths(x) / R_SKIRT).clamp(max=1.0) ** 2).sum(1, keepdim=True)
    return torch.where(in_box(x) > 0, torch.full_like(skirt, W_IN), skirt)

def push_out(x, t):
    """Solo población: la masa dentro de un obstáculo paga un costo creciente con la profundidad, cuyo gradiente indica la salida más cercana."""
    d = (BOX_W * torch.relu(box_depths(x))).sum(1, keepdim=True)
    if C["hammers"]:
        d = d + torch.relu(HAMMER_R - hammer_dist(x, t)).sum(0)
    return W_PUSH * d + W_OFF * inside_any(x, t)

def tunnel_cost(xa, xb):
    """Evita que G atraviese muros entre t y t + h: si el segmento xa-xb cruza una caja, se penaliza
    según la distancia al extremo del muro, de modo que el cruce se desliza hacia la abertura más cercana."""
    d = (xb - xa)[:, :2]
    along_x = d[:, 0:1].abs() >= d[:, 1:2].abs()                   
    cost = torch.zeros(xa.shape[0], 1, device=xa.device)
    for s in torch.rand(SWEEP_PTS, xa.shape[0], 1, device=xa.device):   
        p = xa + s * (xb - xa)
        X, Y = p[:, 0:1], p[:, 1:2]
        for b in C["boxes"]:
            x0, x1, y0, y1 = b[:4]
            inside = ((X > x0) & (X < x1) & (Y > y0) & (Y < y1)).float()
            side = torch.where(along_x, torch.minimum(Y - y0, y1 - Y), torch.minimum(X - x0, x1 - X))
            cost = cost + inside * (1 + DEPTH_GAIN * side)
    return W_PUSH / DEPTH_GAIN * cost / SWEEP_PTS

def _faces():
    """Cada borde de caja dentro del mapa como fila (inicio x, y, fin x, y, normal exterior x, y)."""
    rows = []
    for b in C["boxes"]:
        x0, x1, y0, y1 = b[:4]
        ya, yb, xa, xb = max(y0, YL[0]), min(y1, YL[1]), max(x0, XL[0]), min(x1, XL[1])
        rows += [(x0, ya, x0, yb, -1.0, 0.0)] * (x0 > XL[0]) + [(x1, ya, x1, yb, 1.0, 0.0)] * (x1 < XL[1])
        rows += [(xa, y0, xb, y0, 0.0, -1.0)] * (y0 > YL[0]) + [(xa, y1, xb, y1, 0.0, 1.0)] * (y1 < YL[1])
    return torch.tensor(rows, dtype=torch.float32, device=device)

BOX_W = torch.tensor([[b[4] if len(b) > 4 else 1.0 for b in C["boxes"]]], device=device) # multiplicador por caja
FACES = _faces()
FACE_LEN = (FACES[:, 2:4] - FACES[:, 0:2]).norm(dim=1)

def sample_faces(n):
    """n puntos en las caras de los muros (apenas por fuera), uniformes por longitud, con sus normales."""
    f = FACES[torch.multinomial(FACE_LEN, n, replacement=True)]
    p = sample_rho0(n)                                             
    p[:, :2] = f[:, 0:2] + torch.rand(n, 1, device=device) * (f[:, 2:4] - f[:, 0:2]) + 0.01 * f[:, 4:6]
    return p, f[:, 4:6]
###
def hammer_centres(t):
    """Centros de todos los martillos en los tiempos t, forma (n_martillos, B, 2). Hace que f dependa del tiempo."""
    if not C["hammers"]:
        return torch.zeros(0, t.shape[0], 2, device=t.device)
    return torch.stack([torch.cat([torch.full_like(t, hx), hy + amp * torch.sin(2 * np.pi * fr * (t - t0))], 1)
                        for hx, hy, amp, fr, t0 in C["hammers"]])

def hammer_dist(x, t):
    """Distancia de cada punto al centro de cada martillo, forma (H, B, 1)."""
    return torch.sqrt(((x[None, :, :2] - hammer_centres(t)) ** 2).sum(-1, keepdim=True) + 1e-8)

def hammer(x, t):
    """Costo de martillos en f: W_IN dentro del disco y, fuera, un escalón suave más una rampa que decae con la distancia."""
    if not C["hammers"]:
        return torch.zeros_like(t)
    depth = HAMMER_R - hammer_dist(x, t)                        
    near = W_HAMMER * (torch.sigmoid(SHARP * (depth + WALL_MARGIN)) + DEPTH_GAIN * torch.relu(depth + WALL_MARGIN))
    near = torch.where(depth > 0, torch.zeros_like(near), near).sum(0)
    return torch.where((depth > 0).any(0), torch.full_like(near, W_IN), near)

def obstacle_depth(x, t):
    """Profundidad dentro del obstáculo más cercano tal como se dibuja: > 0 dentro, < 0 fuera."""
    depth = box_depths(x).max(1, keepdim=True)[0]
    if C["hammers"]:
        depth = torch.maximum(depth, (HAMMER_R - hammer_dist(x, t)).max(0)[0])
    return depth

@torch.no_grad()
def partners(G, t):
    """N_PARTNERS muestras independientes de rho_t para cada agente, en los mismos tiempos t. Sin gradiente."""
    B = t.shape[0]
    return G(sample_rho0(N_PARTNERS * B), t.repeat(N_PARTNERS, 1)).view(N_PARTNERS, B, DIM)

def congestion(x, x2):
    """Estimador de congestión del repo: promediar K(x - x2) = 1 / (1 + |x - x2|^2) sobre muestras
    independientes x2 da (K * rho_t)(x) sin construir la matriz N x N. Se suma un espacio personal de corto alcance."""
    d2 = ((x[None, :, :2] - x2[:, :, :2]) ** 2).sum(-1, keepdim=True)          
    crowd = W_CONG / (1 + d2)                                                   # núcleo del repo, largo alcance
    space = W_PS * torch.exp(-d2 / (2 * PS_R ** 2))                             # espacio personal, corto alcance
    return (crowd + space).mean(0)

def rush(x):
    """Impaciencia: cada momento lejos de la meta cuesta W_RUSH por distancia, así llegar temprano conviene."""
    return (W_RUSH / W_GOAL) * g(x)

def sample_rho0(n):
    return MU0 + STD0 * torch.randn(n, DIM, device=device)

def sample_explore(n):
    """Puntos de exploración para el residuo HJB: uniformes en el mapa, con una fracción cerca de las caras de los muros."""
    x = sample_rho0(n)
    x[:, 0] = XL[0] + (XL[1] - XL[0]) * torch.rand(n, device=device)
    x[:, 1] = YL[0] + (YL[1] - YL[0]) * torch.rand(n, device=device)
    k = int(NEAR_WALL * n)
    p, normal = sample_faces(k)
    x[:k, :2] = p[:, :2] + NEAR_R * torch.rand(k, 1, device=device) * normal
    return x

def sample_t(n):
    return T * torch.rand(n, 1, device=device)

# Operador HJB con autograd (get_hjb_loss + get_trace del repo) 
def hjb_terms(phi, x, t):
    """Devuelve d_t phi + nu Lap phi - H(grad phi) en (x, t) y grad phi.
    Truco del Laplaciano del repo: se repite el batch DIM veces, la copia k se contrae con e_k y una sola llamada a autograd da la diagonal del Hessiano.
    El término de obstáculos de phi se suma al final a grad phi y d_t phi (su Laplaciano se omite)."""
    B = x.shape[0]
    x_rep = x.repeat(DIM, 1)                                   
    t_rep = t.repeat(DIM, 1).requires_grad_(True)              # hoja nueva: d_t phi parcial
    out = phi.base(x_rep, t_rep)                              
    phi_x, phi_t = torch.autograd.grad(out.sum(), (x_rep, t_rep), create_graph=True)
    E = torch.eye(DIM, device=device).repeat_interleave(B, dim=0)       # el bloque k de filas contiene e_k
    hess_rows = torch.autograd.grad(phi_x, x_rep, grad_outputs=E, create_graph=True)[0]  # e_k^T Hess phi
    lap = (hess_rows * E).sum(1).view(DIM, B).sum(0).unsqueeze(1)       # suma de d^2 phi / dx_k^2, (B, 1)
    d_x, d_t = inside_depth_derivs(x, t)
    grad_phi = phi_x[:B] + phi.slope() * d_x                            # gradiente de phi completo
    return phi_t[:B] + phi.slope() * d_t + NU * lap - ham(grad_phi), grad_phi

def set_requires_grad(net, flag):
    for p in net.parameters():
        p.requires_grad_(flag)

# Entrenamiento 
def train():
    G, phi = Generator().to(device), Phi().to(device)
    opt_G = torch.optim.Adam(G.parameters(), lr=LR_G, betas=BETAS, weight_decay=WD_G)
    opt_phi = torch.optim.Adam(phi.parameters(), lr=LR_PHI, betas=BETAS, weight_decay=WD_PHI)

    # Tasas constantes el 70% inicial y luego decaimiento lineal al 10%, para que ambos jugadores se asienten.
    decay = lambda it: 1.0 if (not LR_DECAY or it < 0.7 * ITERS) else 1.0 - 0.9 * (it - 0.7 * ITERS) / (0.3 * ITERS)
    sched_G = torch.optim.lr_scheduler.LambdaLR(opt_G, decay)
    sched_phi = torch.optim.lr_scheduler.LambdaLR(opt_phi, decay)
    hist = {"loss_phi": [], "loss_G": [], "HJB residual": []}
    buf = []  # buffer del historial en GPU

    # Calentamiento de G 
    # Partir de "correr recto manteniendo la altura" evita que los pesos iniciales decidan el carril de toda la multitud:
    # cada agente choca con la isla de su lado y es empujado hacia ese lado.
    x_stop = min(b[0] for b in C["boxes"]) - 0.25                         
    opt_warm = torch.optim.Adam(G.parameters(), lr=1e-3)
    t_warm = time.time()
    for it in range(WARMUP_ITERS):
        if it % 10 == 0 or it == WARMUP_ITERS - 1:
            progress(it + 1, WARMUP_ITERS, t_warm, "warm start")
        z, t = sample_rho0(BATCH), sample_t(BATCH)
        target = z.clone()
        straight = z[:, 0] + (t[:, 0] / T) * (GOAL[0] - z[:, 0])       
        if WARM_START == "stop":
            straight = torch.minimum(straight, torch.maximum(z[:, 0], torch.full_like(straight, x_stop)))
        target[:, 0] = straight
        loss_warm = ((G(z, t) - target) ** 2).mean()
        opt_warm.zero_grad(), loss_warm.backward(), opt_warm.step()
    log(f"warm start done, fit error {loss_warm.item():.4f}", fresh=True)
    t_start = time.time()
    for it in range(ITERS + 1):
        if it % 10 == 0 or it == ITERS:
            progress(it, ITERS, t_start)
        # (1) Paso de phi (discriminador): maximiza el Lagrangiano
        set_requires_grad(phi, True), set_requires_grad(G, False)
        z, t = sample_rho0(BATCH), sample_t(BATCH)
        with torch.no_grad():
            x = G(z, t)                                     # x ~ rho(., t)
            x2 = partners(G, t)                             # copias independientes en el mismo t
            # Puntos de exploración: la HJB debe cumplirse en todo el mapa, no solo donde está la multitud.
            xe = sample_explore(BATCH)
            crowd = lambda y: rush(y) + congestion(y, x2)
            FF = walls(x) + hammer(x, t) + crowd(x)                          # f(x, rho, t) en la multitud
            FFe = walls(xe) + hammer(xe, t) + crowd(xe)                      # y en los puntos de exploración
            w, we = IN_WEIGHT / (IN_WEIGHT + W_IN * inside_any(x, t)), IN_WEIGHT / (IN_WEIGHT + W_IN * inside_any(xe, t))
            xf, normal = sample_faces(N_FACE)               # puntos en caras de muros, con normales exteriores
            tf = sample_t(N_FACE)
        # una sola pasada de autograd para los tres conjuntos de puntos
        pts = torch.cat([x, xe, xf]).requires_grad_(True)
        lhs_all, grad_all = hjb_terms(phi, pts, torch.cat([t, t, tf]))
        lhs, lhs_e, grad_f = lhs_all[:BATCH], lhs_all[BATCH:2 * BATCH], grad_all[2 * BATCH:]
        phi0 = phi(sample_rho0(BATCH), torch.zeros(BATCH, 1, device=device)).mean()  #
        hjb_res = (w * (lhs + FF).abs()).mean()             # residuo HJB en la multitud
        explore_res = (we * (lhs_e + FFe).abs()).mean()

        # Condición de cara de muro: fuera del muro, el control no debe apuntar hacia adentro (grad phi . n <= 0).
        # Evita pozos junto al muro, invisibles en los puntos de muestra. Se apaga hacia T.
        face = ((1 - tf / T) * torch.relu((grad_f[:, :2] * normal).sum(1, keepdim=True))).mean()
        loss_phi = (-(phi0 + T * (w * lhs).mean()) + LAMBDA_HJB * hjb_res + LAMBDA_EXPLORE * explore_res
                    + LAMBDA_FACE * face)
        opt_phi.zero_grad(), loss_phi.backward(), opt_phi.step()

        # (2) Paso del generador: minimiza el Lagrangiano 
        set_requires_grad(phi, False), set_requires_grad(G, True)
        z, t = sample_rho0(BATCH), sample_t(BATCH)
        x, x2 = G(z, t), partners(G, t)                     
        lhs, grad_phi = hjb_terms(phi, x, t)  

        # Costo de congestión: la multitud es una densidad dada, así que el gradiente fluye solo por x.
        lagrangian = lhs + walls(x) + hammer(x, t) + rush(x) + congestion(x, x2)   # el mismo f que en la HJB
        # más la penalización propia de la población por masa dentro de obstáculos
        loss_G = T * (lagrangian + push_out(x, t)).mean()
        # y ningún camino de G puede atravesar un muro entre t y t + SWEEP_H
        t_next = torch.clamp(t + SWEEP_H, max=T)
        x_next = G(z, t_next)
        loss_G = loss_G + T * tunnel_cost(x, x_next).mean()
        # Consistencia con Fokker-Planck: entre t y t + SWEEP_H la población debe avanzar según v* = -grad_p H(grad phi).
        v_star = velocity(grad_phi.detach())
        flow = (x_next - x - v_star * (t_next - t)) / SWEEP_H
        loss_G = loss_G + W_FLOW * T * (flow ** 2).sum(1).mean()
        opt_G.zero_grad(), loss_G.backward(), opt_G.step()
        sched_G.step(), sched_phi.step()

        # Los valores se quedan en GPU y se copian cada 500 iteraciones para no frenar el entrenamiento.
        buf.append(torch.stack([loss_phi.detach(), loss_G.detach(), hjb_res.detach()]))
        if it % 500 == 0 or it == ITERS:
            vals = torch.stack(buf).cpu().tolist()
            buf = []
            for row in vals:
                for k, v in zip(hist, row):
                    hist[k].append(v)
            lp, lg, hr = vals[-1]
            train.info = dict(device=str(device), it_per_s=it / max(time.time() - t_start, 1e-9))
            log(f"it {it:6d} | loss_phi {lp:8.3f} | loss_G {lg:8.3f} | HJB residual {hr:7.4f} | {train.info['it_per_s']:5.1f} it/s")
    torch.save({"G": G.state_dict(), "phi": phi.state_dict(), "hist": hist, "info": train.info}, CKPT)
    return G, phi, hist

# visualización 
@torch.no_grad()
def gen_at(G, z, t):
    return G(z, torch.full((z.shape[0], 1), float(t), device=device)).cpu()

def project_out(X, t):
    """Frontera reflectante para la SDE: un agente que termina dentro de una caja o martillo se devuelve
    justo afuera. Devuelve X y una máscara de quiénes fueron movidos."""
    moved = torch.zeros(X.shape[0], dtype=torch.bool, device=X.device)
    x, y = X[:, 0], X[:, 1]
    for b in C["boxes"]:
        x0, x1, y0, y1 = b[:4]
        inside = (x > x0) & (x < x1) & (y > y0) & (y < y1)
        if inside.any():
            edge = torch.stack([x - x0, x1 - x, y - y0, y1 - y], 1).argmin(1)    # borde más cercano
            x = torch.where(inside & (edge == 0), torch.full_like(x, x0 - 1e-3), x)
            x = torch.where(inside & (edge == 1), torch.full_like(x, x1 + 1e-3), x)
            y = torch.where(inside & (edge == 2), torch.full_like(y, y0 - 1e-3), y)
            y = torch.where(inside & (edge == 3), torch.full_like(y, y1 + 1e-3), y)
            moved |= inside
    for c in hammer_centres(torch.full((X.shape[0], 1), float(t), device=X.device)):  
        d = torch.stack([x, y], 1) - c
        r = d.norm(dim=1, keepdim=True).clamp_min(1e-6)
        inside = (r[:, 0] < HAMMER_R)
        push = c + d / r * (HAMMER_R + 1e-3)                                      
        x = torch.where(inside, push[:, 0], x)
        y = torch.where(inside, push[:, 1], y)
        moved |= inside
    for b in C["boxes"] if C["hammers"] else []:  # un martillo pudo empujar a alguien dentro de un muro
        x0, x1, y0, y1 = b[:4]
        inside = (x > x0) & (x < x1) & (y > y0) & (y < y1)
        if inside.any():
            edge = torch.stack([x - x0, x1 - x, y - y0, y1 - y], 1).argmin(1)
            x = torch.where(inside & (edge == 0), torch.full_like(x, x0 - 1e-3), x)
            x = torch.where(inside & (edge == 1), torch.full_like(x, x1 + 1e-3), x)
            y = torch.where(inside & (edge == 2), torch.full_like(y, y0 - 1e-3), y)
            y = torch.where(inside & (edge == 3), torch.full_like(y, y1 + 1e-3), y)
    X = X.clone()
    X[:, 0], X[:, 1] = x, y
    return X, moved

MAX_MOVE = 0.08  # máximo desplazamiento de drift por subpaso de la SDE

def simulate_sde(phi, z, n_steps, noise=True, reflect=None):
    """Euler-Maruyama de dX = v*(X, t) dt + sqrt(2 nu) dW usando solo phi: verificación independiente
    del punto silla. noise=False da la ruta planeada de cada agente; reflect activa project_out.
    Guarda en simulate_sde.contacts el % de agentes que tocaron un obstáculo y en max_depth la mayor profundidad."""
    reflect = REFLECT if reflect is None else reflect
    # Subpasos de a lo más 0.004 y drift limitada a MAX_MOVE, para que ningún agente cruce un muro en un paso.
    sub = max(1, int(np.ceil((T / n_steps) / 0.004)))
    dt, X, path = T / (n_steps * sub), z.clone(), [z.cpu()]
    touched = torch.zeros(z.shape[0], dtype=torch.bool, device=z.device)
    deepest = 0.0
    for k in range(n_steps * sub):
        Xg = X.detach().requires_grad_(True)
        p = torch.autograd.grad(phi(Xg, torch.full((X.shape[0], 1), k * dt, device=device)).sum(), Xg)[0]
        move = velocity(p) * dt
        mn = move[:, :2].norm(dim=1, keepdim=True)
        move = move * torch.clamp(MAX_MOVE / (mn + 1e-12), max=1.0)
        X = (X + move + (np.sqrt(2 * NU * dt) * torch.randn_like(X) if noise else 0)).detach()
        depth = obstacle_depth(X, torch.full((X.shape[0], 1), (k + 1) * dt, device=device))[:, 0]
        touched |= depth > 0
        deepest = max(deepest, depth.max().item())
        if reflect:
            X, _ = project_out(X, (k + 1) * dt)
        if (k + 1) % sub == 0:
            path.append(X.detach().cpu())
    simulate_sde.contacts = 100 * touched.float().mean().item()
    simulate_sde.max_depth = deepest
    return torch.stack(path)                             

def illegal(pts, t):
    """% de puntos dentro de un obstáculo (caja o disco de martillo)."""
    x = pts.to(device)
    bad = (box_depths(x) > 0).any(1)
    if C["hammers"]:
        bad |= (hammer_dist(x, torch.full((x.shape[0], 1), float(t), device=device)) < HAMMER_R).any(0)[:, 0]
    return 100 * bad.float().mean().item()

def tunnelling(frames):
    """% de caminos (mismo agente o mismo z entre cuadros) que atraviesan una caja al menos una vez,
    probando 8 puntos por segmento y contando solo si la profundidad supera 0.05."""
    hit = torch.zeros(frames[0].shape[0], dtype=torch.bool, device=device)
    for a, b in zip(frames[:-1], frames[1:]):
        for s in torch.linspace(0.0, 1.0, 8):
            hit |= (box_depths((a + s * (b - a)).to(device)) > 0.05).any(1)
    return 100 * hit.float().mean().item()

def symmetry_error(frames):
    """Error de simetría espejo: en cada cuadro, entre agentes fuera del eje central (|y| > 0.1), la fracción
    superior debería ser 50%. Devuelve el promedio de |fracción - 50| en puntos porcentuales."""
    errs = []
    for pts in frames:
        a, b = (pts[:, 1] > 0.1).sum().item(), (pts[:, 1] < -0.1).sum().item()
        if a + b > 0.2 * pts.shape[0]:
            errs.append(abs(a / (a + b) - 0.5) * 100)
    return float(np.mean(errs)) if errs else 0.0

def out_of_bounds(pts):
    """% de puntos fuera del mapa."""
    x, y = pts[:, 0], pts[:, 1]
    return 100 * ((x < XL[0]) | (x > XL[1]) | (y < YL[0]) | (y > YL[1])).float().mean().item()

def qualified(pts):
    return 100 * ((((pts[:, :2] - torch.tensor(GOAL)) ** 2).sum(1).sqrt() < FINISH_R).float().mean().item())

def course_image():
    xs, ys = torch.meshgrid(torch.linspace(*XL, 300), torch.linspace(*YL, 200), indexing="xy")
    pts = torch.zeros(xs.numel(), DIM, device=device)
    pts[:, 0], pts[:, 1] = xs.flatten().to(device), ys.flatten().to(device)
    img = in_box(pts).reshape(xs.shape).cpu().numpy()
    img[img < 0.5] = float("nan")                           # transparente fuera de los muros
    return img

def draw_course(ax, t, img):
    ax.imshow(img, extent=(*XL, *YL), origin="lower", cmap="Greys", vmin=0, vmax=1, zorder=2)
    for c in hammer_centres(torch.tensor([[float(t)]]))[:, 0]:
        ax.add_patch(plt.Circle((c[0].item(), c[1].item()), HAMMER_R, color="crimson", alpha=0.6, zorder=3))
    ax.add_patch(plt.Circle(GOAL, FINISH_R, fill=False, ls="--", color="goldenrod", zorder=3))
    ax.scatter(*GOAL, marker="*", s=250, c="gold", edgecolors="k", zorder=3)   # bajo los agentes
    ax.set_xlim(*XL), ax.set_ylim(*YL), ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])

def save(name, saver):
    """Guarda en OUT_DIR; si el archivo está abierto (OSError en Windows), usa un nombre numerado."""
    path, k = os.path.join(OUT_DIR, name), 1
    while True:
        try:
            saver(path)
            return print(f"saved {path}")
        except OSError:
            path, k = os.path.join(OUT_DIR, f"{k}_{name}"), k + 1
            if k > 20:
                raise

def progress(done, total, t0, label="training", width=30):
    """Barra de progreso en una línea, reescrita en el lugar, con porcentaje, velocidad y tiempo restante."""
    if not sys.stdout.isatty():                          # si se redirige a un archivo, no hay barra
        return
    frac = min(max(done / max(total, 1), 0.0), 1.0)
    el = time.time() - t0
    rate = done / el if el > 0 else 0.0
    eta = int((total - done) / rate) if rate > 0 else 0
    bar = "#" * int(width * frac) + "-" * (width - int(width * frac))
    sys.stdout.write(f"\r{label} [{bar}] {100 * frac:5.1f}% | {done}/{total} | {rate:5.1f} it/s | ETA {eta // 3600:02d}:{eta % 3600 // 60:02d}:{eta % 60:02d}  ")
    sys.stdout.flush()

def log(msg, fname="out.txt", fresh=False):
    """Imprime y agrega a OUT_DIR/<fname> (out.txt = log de entrenamiento, metrics.txt = métricas)."""
    if sys.stdout.isatty():
        sys.stdout.write("\r" + " " * 100 + "\r")  # borra la línea de la barra de progreso
    print(msg)
    with open(os.path.join(OUT_DIR, fname), "w" if fresh else "a", encoding="utf-8") as f:
        f.write(msg + "\n")

def write_csv(hist):
    """Escribe el historial de entrenamiento en OUT_DIR/out.csv."""
    with open(os.path.join(OUT_DIR, "out.csv"), "w", encoding="utf-8") as f:
        f.write("it," + ",".join(hist) + "\n")
        for it, row in enumerate(zip(*hist.values())):
            f.write(f"{it}," + ",".join(f"{v:.6f}" for v in row) + "\n")

def scatter_agents(ax, pts, col):
    ax.scatter(pts[:, 0], pts[:, 1], c=col, cmap="coolwarm", vmin=-2, vmax=2, s=5, zorder=4)

def plot_training(hist):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
    for ax, (name, v) in zip(axes, hist.items()):
        v, w = np.array(v), min(200, len(v))       # ventana del promedio móvil
        ax.plot(v, alpha=0.25), ax.plot(np.arange(w - 1, len(v)), np.convolve(v, np.ones(w) / w, "valid"))
        ax.set_title(name), ax.set_xlabel("iteration")
    axes[2].set_yscale("log")
    fig.tight_layout(), save("training.png", lambda p: fig.savefig(p, dpi=150)), plt.show()

def plot_snapshots(G, phi, n=800, fracs=(0.0, 0.25, 0.5, 0.75, 1.0), n_steps=100):
    """Fila superior: generador G(z, t). Fila inferior: agentes SDE guiados por phi.
    El color es la altura inicial z_2, para ver quién toma qué carril. También calcula y guarda las métricas."""
    z = sample_rho0(n)
    col, sde, img = z[:, 1].cpu(), simulate_sde(phi, z, n_steps), course_image()
    fig, axes = plt.subplots(2, len(fracs), figsize=(3.4 * len(fracs), 5.2))
    times = [f * T for f in fracs]                      # tiempos de las imágenes como fracción del horizonte
    for j, t in enumerate(times):
        for i, pts in enumerate([gen_at(G, z, t), sde[round(t / T * n_steps)]]):
            draw_course(axes[i, j], t, img), scatter_agents(axes[i, j], pts, col)
            top = 100 * (pts[:, 1] > 0).float().mean().item()   # 50% = división simétrica
            axes[i, j].set_title(f"t={t:.2f} | qual {qualified(pts):.0f}% | top {top:.0f}% | "
                                 f"illegal {illegal(pts, t):.1f}%", fontsize=8)
    axes[0, 0].set_ylabel("density: generator $G_\\theta(z,t)$"), axes[1, 0].set_ylabel("agents: SDE, $v=-\\nabla_pH(\\nabla\\phi_\\omega)$")
    ts = [k * T / n_steps for k in range(n_steps + 1)]
    contacts, deepest = simulate_sde.contacts, simulate_sde.max_depth   # de la llamada a simulate_sde anterior
    torch.manual_seed(SEED + 1)
    other = simulate_sde(phi, z, n_steps, reflect=not REFLECT)          # mismos agentes con el otro valor de REFLECT
    other_contacts, other_qual = simulate_sde.contacts, qualified(other[n_steps])
    gen = [gen_at(G, z, ts[k]) for k in range(n_steps + 1)]
    ill_sde = [illegal(sde[k], ts[k]) for k in range(n_steps + 1)]
    ill_gen = [illegal(gen[k], ts[k]) for k in range(n_steps + 1)]
    oob_sde = [out_of_bounds(sde[k]) for k in range(n_steps + 1)]
    oob_gen = [out_of_bounds(gen[k]) for k in range(n_steps + 1)]
    # velocidades entre cuadros consecutivos y tiempo pegado a un obstáculo
    dt_f = T / n_steps
    spd_sde = torch.stack([(sde[k + 1] - sde[k])[:, :2].norm(dim=1) / dt_f for k in range(n_steps)])
    spd_gen = torch.stack([(gen[k + 1] - gen[k])[:, :2].norm(dim=1) / dt_f for k in range(n_steps)])
    jerk_sde = (spd_sde[1:] - spd_sde[:-1]).abs().median().item()       # cambio típico de velocidad entre cuadros
    near = [(obstacle_depth(sde[k].to(device), torch.full((n, 1), ts[k], device=device)) > -0.05).float().mean().item()
            for k in range(n_steps + 1)]
    top_sde = 100 * (sde[n_steps // 2][:, 1] > 0).float().mean().item()
    top_gen = 100 * (gen[n_steps // 2][:, 1] > 0).float().mean().item()
    m = dict(course=COURSE, seed=SEED, dim=DIM, symmetric=bool(C.get("symmetric", False)),
             reflect=bool(REFLECT), sde_contacts=contacts, sde_max_depth=deepest, sde_contacts_other=other_contacts,
             sde_qualified_T_other=other_qual,
             sde_illegal_max=max(ill_sde), gen_illegal_mean=float(np.mean(ill_gen)),
             gen_illegal_max=max(ill_gen), sde_out_of_bounds_max=max(oob_sde), gen_out_of_bounds_max=max(oob_gen),
             sde_qualified_T=qualified(sde[n_steps]), gen_qualified_T=qualified(gen[n_steps]),
             sde_top_half=top_sde, gen_top_half=top_gen,
             sde_symmetry_error=symmetry_error(list(sde)), gen_symmetry_error=symmetry_error(gen),
             sde_speed_p50=spd_sde.median().item(), sde_speed_p99=spd_sde.quantile(0.99).item(),
             gen_speed_p50=spd_gen.median().item(), gen_speed_p99=spd_gen.quantile(0.99).item(),
             sde_speed_change=jerk_sde, sde_near_wall=100 * float(np.mean(near)),
             sde_tunnel=tunnelling(list(sde)), gen_tunnel=tunnelling(gen))
    log(f"[{COURSE} seed {SEED}]  (SDE = agents following phi, GEN = generator density)", fname="metrics.txt", fresh=True)
    mode = "with reflection" if REFLECT else "NO reflection: only phi keeps them out"
    log(f"SDE agents, {mode}", fname="metrics.txt")
    log(f"inside obstacles:   SDE max {m['sde_illegal_max']:.2f}% at one time; {contacts:.1f}% of agents were inside one"
        f" at some moment, deepest {deepest:.3f}   |  GEN mean {m['gen_illegal_mean']:.2f}%, max {m['gen_illegal_max']:.2f}%",
        fname="metrics.txt")
    log(f"same agents {'without' if REFLECT else 'with'} reflection: {other_contacts:.1f}% "
        + ("were inside an obstacle at some moment" if REFLECT else "needed it")
        + f", {other_qual:.1f}% in the zone at T", fname="metrics.txt")
    log(f"paths through walls: SDE {m['sde_tunnel']:.2f}%   |  GEN {m['gen_tunnel']:.2f}%   (share of paths that ever cut"
        f" through a wall box between two frames)", fname="metrics.txt")
    log(f"out of the map:     SDE max {m['sde_out_of_bounds_max']:.2f}%   |  GEN max {m['gen_out_of_bounds_max']:.2f}%",
        fname="metrics.txt")
    log(f"qualified at T:     SDE {m['sde_qualified_T']:.1f}%   |  GEN {m['gen_qualified_T']:.1f}%", fname="metrics.txt")
    log(f"speed p50 / p99:    SDE {m['sde_speed_p50']:.1f} / {m['sde_speed_p99']:.1f}   |  GEN {m['gen_speed_p50']:.1f}"
        f" / {m['gen_speed_p99']:.1f}   (VMAX {VMAX:.1f}; SDE frame to frame change {jerk_sde:.2f})", fname="metrics.txt")
    log(f"hugging obstacles:  SDE {m['sde_near_wall']:.2f}% of agent time within 0.05 of an obstacle", fname="metrics.txt")
    log(f"top share at T/2:   SDE {top_sde:.1f}%   |  GEN {top_gen:.1f}%"
        + ("   (symmetric course: 50% expected)" if m["symmetric"] else "   (course not symmetric)"), fname="metrics.txt")
    log(f"symmetry error:     SDE {m['sde_symmetry_error']:.1f}   |  GEN {m['gen_symmetry_error']:.1f}   (average"
        f" |top share - 50| over the run, agents off the centre line; 0 = perfectly mirror symmetric)", fname="metrics.txt")
    with open(os.path.join(OUT_DIR, "metrics.csv"), "w", encoding="utf-8") as f:
        f.write("t,illegal_sde,illegal_generator,out_of_bounds_sde,out_of_bounds_generator\n")
        for k in range(n_steps + 1):
            f.write(f"{ts[k]:.4f},{ill_sde[k]:.3f},{ill_gen[k]:.3f},{oob_sde[k]:.3f},{oob_gen[k]:.3f}\n")
    fig.tight_layout(), save("snapshots.png", lambda p: fig.savefig(p, dpi=150)), plt.show()
    return m

def plot_paths(phi, n=150, steps=100):
    """Rutas reales: cada agente sigue el control aprendido sin ruido (su plan).
    A diferencia de t -> G(z, t), estas sí son trayectorias."""
    z = sample_rho0(n)
    paths, cmap = simulate_sde(phi, z, steps, noise=False), plt.get_cmap("coolwarm")
    fig, ax = plt.subplots(figsize=(8, 5))
    draw_course(ax, C["draw_t"], course_image())
    for k in range(n):
        ax.plot(paths[:, k, 0], paths[:, k, 1], color=cmap((z[k, 1].item() + 2) / 4), lw=0.8, alpha=0.7, zorder=4)
    ax.set_title(f"agent routes under the learned control, noise off (hammers drawn at $t={C['draw_t']}$)")
    fig.tight_layout(), save("routes.png", lambda p: fig.savefig(p, dpi=150)), plt.show()

def make_gif(G, phi, n=600, frames=61, fname="fall_guys_apacnet.gif"):
    """Animación: a la izquierda la multitud del generador, a la derecha los agentes SDE, sobre la función de valor phi."""
    z = sample_rho0(n)
    col, sde, img = z[:, 1].cpu(), simulate_sde(phi, z, frames - 1), course_image()
    xs, ys = np.meshgrid(np.linspace(*XL, 90), np.linspace(*YL, 60))
    grid = torch.zeros(xs.size, DIM, device=device)
    grid[:, 0] = torch.tensor(xs.ravel(), dtype=torch.float32, device=device)
    grid[:, 1] = torch.tensor(ys.ravel(), dtype=torch.float32, device=device)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    def update(k):
        t = k / (frames - 1) * T
        with torch.no_grad():
            V = phi(grid, torch.full((grid.shape[0], 1), t, device=device)).reshape(xs.shape).cpu().numpy()
        V = np.minimum(V, np.quantile(V, 0.95))                # los muros disparan phi; se recorta para dar contraste
        for ax, pts, name in zip(axes, [gen_at(G, z, t), sde[k]], ["generator $G_\\theta$", "SDE agents"]):
            ax.clear(), ax.contourf(xs, ys, V, levels=20, cmap="viridis", alpha=0.35, zorder=1)
            draw_course(ax, t, img), scatter_agents(ax, pts, col)
            ax.set_title(f"{name}   t = {t:.2f}   qualified {qualified(pts):.0f}%")

    anim = FuncAnimation(fig, update, frames=frames)
    save(fname, lambda p: anim.save(p, writer=PillowWriter(fps=10)))
    plt.close(fig)

def run_course():
    """Ejecuta todo para la pista y semilla elegidas: carga el modelo si existe (salvo RETRAIN=1), si no entrena,
    y luego escribe logs y gráficos."""
    print(f"===== course: {COURSE} | seed: {SEED} | device: {device} (output folder: {OUT_DIR}) =====")
    if os.path.exists(CKPT) and os.environ.get("RETRAIN", "0") != "1":   # permite replotear al instante
        G, phi, ck = Generator().to(device), Phi().to(device), torch.load(CKPT, map_location=device)
        G.load_state_dict(ck["G"]), phi.load_state_dict(ck["phi"])
        hist, info = ck["hist"], ck.get("info", {})
    else:
        G, phi, hist = train()
        info = train.info
    write_csv(hist)
    plot_training(hist)
    m = plot_snapshots(G, phi)
    m["hjb_residual_end"] = float(np.mean(hist["HJB residual"][-2000:]))
    m["loss_phi_min"] = float(np.min(hist["loss_phi"]))
    m["device"], m["it_per_s"] = info.get("device", "?"), float(info.get("it_per_s", 0.0))
    # detecta divergencia (loss_phi muy por debajo de su nivel final) o un residuo que no bajó
    m["training_ok"] = bool(m["loss_phi_min"] > float(np.mean(hist["loss_phi"][-2000:])) - 30 and m["hjb_residual_end"] < 1.5)
    log(f"training:           HJB residual at the end {m['hjb_residual_end']:.2f}, lowest loss_phi {m['loss_phi_min']:.1f}"
        f"  ->  {'OK' if m['training_ok'] else 'SUSPICIOUS (runaway or residual too high)'}", fname="metrics.txt")
    with open(os.path.join(OUT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)
    plot_paths(phi), make_gif(G, phi)
    plt.close("all")
    return G, phi, hist

def write_summary(root="."):
    """Reúne el metrics.json de cada carpeta out_* en summary.csv, summary.txt y summary.png."""
    rows = []
    for d in sorted(os.listdir(root)):
        f = os.path.join(root, d, "metrics.json")
        if d.startswith("out_") and os.path.exists(f):
            with open(f, encoding="utf-8") as fh:
                rows.append(json.load(fh))
    if not rows:
        return print("no metrics.json found")
    keys = list(rows[0])
    with open(os.path.join(root, "summary.csv"), "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
    cols = [("run", 24), ("SDE in obst", 11), ("SDE entered", 11), ("deepest", 7), ("SDE hug", 7), ("GEN in obst max", 15),
            ("GEN out map", 11), ("SDE qual", 8), ("GEN qual", 8), ("SDE sym err", 11), ("GEN sym err", 11),
            ("GEN tunnel", 10), ("SDE v99", 7), ("GEN v99", 7), ("HJB res", 7), ("train", 7), ("device", 6), ("it/s", 5)]
    lines = ["  ".join(n.rjust(w) for n, w in cols)]
    for r in rows:
        name = f"{r['course']}{' d' + str(r['dim']) if r.get('dim', 2) != 2 else ''} s{r['seed']}"
        sym = lambda v: f"{v:.1f}" if r["symmetric"] else "n/a"
        vals = [name, f"{r['sde_illegal_max']:.2f}", f"{r['sde_contacts']:.1f}", f"{r.get('sde_max_depth', 0):.3f}",
                f"{r.get('sde_near_wall', 0):.2f}",
                f"{r['gen_illegal_max']:.2f}", f"{r['gen_out_of_bounds_max']:.2f}", f"{r['sde_qualified_T']:.1f}",
                f"{r['gen_qualified_T']:.1f}", sym(r["sde_symmetry_error"]), sym(r["gen_symmetry_error"]),
                f"{r.get('gen_tunnel', 0):.2f}", f"{r.get('sde_speed_p99', 0):.1f}", f"{r.get('gen_speed_p99', 0):.1f}",
                f"{r['hjb_residual_end']:.2f}", "ok" if r.get("training_ok", True) else "SUSPECT",
                str(r.get("device", "?")), f"{r.get('it_per_s', 0):.1f}"]
        lines.append("  ".join(v.rjust(w) for v, (_, w) in zip(vals, cols)))
    lines.append("SDE agents " + ("with reflection" if rows[0].get("reflect") else "WITHOUT reflection: only phi keeps them"
                 " out of obstacles") + ". SDE in obst = largest % inside an obstacle at one time; SDE entered = % of"
                 " agents that were inside one at some moment; deepest = how far in the deepest one got.")
    lines.append("values in %, except v99 (99th percentile speed) and HJB res. sym err = average |top share - 50|"
                 " over the run, agents off the centre line (symmetric courses only)."
                 " hug = % of agent time within 0.05 of an obstacle. GEN tunnel = % of generator paths that ever"
                 " cut through a wall box.")
    with open(os.path.join(root, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    names = [f"{r['course']}\nseed {r['seed']}" for r in rows]
    panels = [("inside obstacles, max %", "sde_illegal_max", "gen_illegal_max"),
              ("qualified at T, %", "sde_qualified_T", "gen_qualified_T"),
              ("symmetry error, average over the run (symmetric courses)", "sde_symmetry_error", "gen_symmetry_error"),
              ("out of the map, max %", "sde_out_of_bounds_max", "gen_out_of_bounds_max"),
              ("99th percentile speed (VMAX about 12)", "sde_speed_p99", "gen_speed_p99")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(max(8, 1.3 * len(rows)), 3.0 * len(panels)))
    xs = np.arange(len(rows))
    for ax, (title, ks, kg) in zip(axes, panels):
        vs = [r.get(ks, 0) if (r["symmetric"] or "symmetry" not in ks) else 0 for r in rows]
        vg = [r.get(kg, 0) if (r["symmetric"] or "symmetry" not in kg) else 0 for r in rows]
        ax.bar(xs - 0.2, vs, 0.4, label="SDE agents"), ax.bar(xs + 0.2, vg, 0.4, label="generator")
        ax.set_title(title, fontsize=10), ax.set_xticks(xs), ax.set_xticklabels(names, fontsize=7)
    axes[0].legend(fontsize=8)
    fig.tight_layout(), fig.savefig(os.path.join(root, "summary.png"), dpi=150), plt.close(fig)
    print(f"saved {os.path.join(root, 'summary.png')}")

if __name__ == "__main__":
    run_course()
