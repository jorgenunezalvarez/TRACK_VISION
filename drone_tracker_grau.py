"""
🚁 Drone Tracker com OpenCV
Rastreamento de objetos em tempo real via webcam
Plataforma: Windows | Python 3.8+
"""

import cv2
import numpy as np
import time
import sys
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from collections import deque

# Serial (opcional — instala com: pip install pyserial)
try:
    from serial_sender import SerialSender
   
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False


# ─────────────────────────────────────────────
#  CONFIGURAÇÕES
# ─────────────────────────────────────────────
@dataclass
class Config:
    # Câmera
    CAMERA_ID: int = 0
    FRAME_WIDTH: int = 1280
    FRAME_HEIGHT: int = 720
    FPS_TARGET: int = 30

    # Tracker OpenCV
    TRACKER_TYPE: str = "CSRT"          # CSRT | KCF | MOSSE | MIL
    TRACKER_ALGORITHMS = {
        "CSRT":  cv2.TrackerCSRT_create,
        "KCF":   cv2.TrackerKCF_create,
        "MOSSE": cv2.legacy.TrackerMOSSE_create,
        "MIL":   cv2.TrackerMIL_create,
    }

    # Visual
    COLOR_TARGET: Tuple  = (0, 255, 100)     # Verde neon
    COLOR_TRAIL: Tuple   = (0, 180, 255)     # Laranja
    COLOR_CROSSHAIR: Tuple = (255, 255, 0)   # Amarelo
    COLOR_ALERT: Tuple   = (0, 0, 255)       # Vermelho
    COLOR_INFO: Tuple    = (200, 200, 200)   # Cinza claro
    COLOR_HUD: Tuple     = (0, 255, 200)     # Ciano

    TRAIL_LENGTH: int    = 60               # Frames de rastro
    BOX_THICKNESS: int   = 2

    # Target Lines (linhas de mira horizontal e vertical)
    TARGET_LINES: bool        = True            # Ativar/desativar via tecla L
    TARGET_LINE_COLOR: Tuple  = (0, 220, 255)   # Ciano claro
    TARGET_LINE_ALPHA: float  = 0.55            # Transparência (0.0–1.0)
    TARGET_LINE_THICKNESS: int = 1
    TARGET_LINE_GAP: int      = 40             # Espaço livre ao redor do crosshair (px)
    TARGET_LABEL_OFFSET: int  = 8              # Distância do label à borda

    # Réguas de ângulo (HUD fixo — lateral direita e topo)
    RULER_COLOR: Tuple      = (180, 230, 180)   # Verde claro (ticks normais)
    RULER_COLOR_ZERO: Tuple = (0, 255, 180)     # Ciano brilhante para 0 graus
    RULER_COLOR_NEG: Tuple  = (100, 180, 255)   # Azul claro para valores negativos
    RULER_ALPHA: float      = 0.80              # Transparência do painel de fundo
    RULER_RIGHT_WIDTH: int  = 58                # Largura da régua lateral direita
    RULER_TOP_HEIGHT: int   = 46                # Altura da régua de topo

    # Botão de target por cor — 4 cores predefinidas
    # Cada entrada: (nome, BGR_display, [(H_low,S_low,V_low), (H_high,S_high,V_high)], ...)
    # Múltiplos ranges para cobrir matizes que cruzam 0/180 (vermelho)
    COLOR_TARGETS = {
        "AZUL":     {
            "bgr":   (200, 80, 20),
            "ranges": [((100, 80, 40), (130, 255, 255))],
        },
        "VERMELHO": {
            "bgr":   (30, 30, 200),
            "ranges": [((0, 100, 60), (10, 255, 255)),
                       ((165, 100, 60), (180, 255, 255))],
        },
        "AMARELO":  {
            "bgr":   (0, 210, 230),
            "ranges": [((18, 80, 80), (38, 255, 255))],
        },
        "BRANCO":   {
            "bgr":   (230, 230, 230),
            "ranges": [((0, 0, 180), (180, 40, 255))],
        },
    }
    COLOR_BTN_ORDER = ["AZUL", "VERMELHO", "AMARELO", "BRANCO"]

    # HUD
    FONT                 = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SMALL           = 0.55
    FONT_MEDIUM          = 0.75

    # Detecção de movimento (background subtraction)
    MOTION_HISTORY: int  = 120
    MIN_CONTOUR_AREA: int = 800
    MAX_CONTOUR_AREA: int = 60000


cfg = Config()


# ─────────────────────────────────────────────
#  MAP RANGE — pixel → graus
# ─────────────────────────────────────────────
def map_range(value: float,
              in_min: float, in_max: float,
              out_min: float, out_max: float,
              clamp: bool = True) -> float:
    """
    Mapeia linearmente `value` do intervalo [in_min, in_max]
    para [out_min, out_max]. Com clamp=True limita ao intervalo de saída.
    """
    if in_max == in_min:
        return out_min
    ratio = (value - in_min) / (in_max - in_min)
    result = out_min + ratio * (out_max - out_min)
    if clamp:
        lo, hi = sorted([out_min, out_max])
        result = max(lo, min(hi, result))
    return result


def pixel_to_degrees(cx: int, cy: int):
    """
    Converte centro do alvo (cx, cy) em ângulos conforme os map_ranges:

    Eixo X (horizontal — YAW):
      cx 609 → 0   :  0.0°  (zona morta central)
      cx 611 → 1220:  +0.1° a +30.0°   (direita = positivo)
      cx 609 →    0:  -0.1° a -30.0°   (esquerda = negativo)

    Eixo Y (vertical — PITCH):
      cy 324 → 0   :  +0.1° a +30.0°   (acima do centro = positivo)
      cy 326 → 650 :  -0.1° a -30.0°   (abaixo do centro = negativo)
    """
    # ── Eixo X ──────────────────────────────────────
    if cx >= 611:
        angle_x = map_range(cx, 611, 1220, 0.1, 30.0)
    elif cx <= 609:
        angle_x = map_range(cx, 609, 0, -0.1, -30.0)
    else:
        angle_x = 0.0   # zona morta  610 px

    # ── Eixo Y ──────────────────────────────────────
    if cy >= 326:
        angle_y = map_range(cy, 326, 650, -0.1, -30.0)
    elif cy <= 324:
        angle_y = map_range(cy, 324, 0, 0.1, 30.0)
    else:
        angle_y = 0.0   # zona morta  325 px

    return round(angle_x, 2), round(angle_y, 2)


def draw_angle_display(frame, angle_x: float, angle_y: float, frame_w: int):
    """
    Painel no canto superior direito mostrando os ângulos calculados
    pelo map_range. Exibe X (YAW) e Y (PITCH) em graus com sinal e barra.
    """
    panel_w = 210
    panel_h = 100
    margin  = cfg.RULER_RIGHT_WIDTH + 6     # não sobrepor a régua lateral
    px      = frame_w - margin - panel_w
    py      = 4

    font    = cfg.FONT
    alpha   = 0.82

    # Fundo
    overlay = frame.copy()
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (5, 12, 5), -1)
    cv2.addWeighted(overlay, 1.0 - alpha, frame, alpha, 0, frame)

    # Borda ciano
    cv2.rectangle(frame, (px, py), (px + panel_w, py + panel_h), cfg.COLOR_HUD, 1)

    # Título
    cv2.putText(frame, "TARGET ANGLE", (px + 8, py + 16),
                font, 0.42, cfg.COLOR_HUD, 1, cv2.LINE_AA)
    cv2.line(frame, (px + 4, py + 20), (px + panel_w - 4, py + 20),
             cfg.COLOR_HUD, 1)

    # ── Eixo X ──────────────────────────────────────
    cx_color = (0, 255, 100) if angle_x >= 0 else (100, 180, 255)
    cv2.putText(frame, "YAW  (X):", (px + 8, py + 38),
                font, 0.40, (180, 180, 180), 1, cv2.LINE_AA)
    lbl_x = f"{angle_x:+.2f} deg"
    cv2.putText(frame, lbl_x, (px + 90, py + 38),
                font, 0.48, cx_color, 1, cv2.LINE_AA)

    # Barra de progresso X
    bar_x0, bar_y0 = px + 8, py + 44
    bar_w = panel_w - 16
    bar_h = 7
    cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h),
                  (30, 40, 30), -1)
    fill_x = int(abs(angle_x) / 30.0 * (bar_w // 2))
    center_bar = bar_x0 + bar_w // 2
    if angle_x >= 0:
        cv2.rectangle(frame, (center_bar, bar_y0),
                      (center_bar + fill_x, bar_y0 + bar_h), cx_color, -1)
    else:
        cv2.rectangle(frame, (center_bar - fill_x, bar_y0),
                      (center_bar, bar_y0 + bar_h), cx_color, -1)
    cv2.line(frame, (center_bar, bar_y0), (center_bar, bar_y0 + bar_h),
             (200, 200, 200), 1)

    # ── Eixo Y ──────────────────────────────────────
    cy_color = (0, 255, 100) if angle_y >= 0 else (100, 180, 255)
    cv2.putText(frame, "PITCH(Y):", (px + 8, py + 70),
                font, 0.40, (180, 180, 180), 1, cv2.LINE_AA)
    lbl_y = f"{angle_y:+.2f} deg"
    cv2.putText(frame, lbl_y, (px + 90, py + 70),
                font, 0.48, cy_color, 1, cv2.LINE_AA)

    # Barra de progresso Y
    bar_y_y0 = py + 76
    cv2.rectangle(frame, (bar_x0, bar_y_y0), (bar_x0 + bar_w, bar_y_y0 + bar_h),
                  (30, 40, 30), -1)
    fill_y = int(abs(angle_y) / 30.0 * (bar_w // 2))
    if angle_y >= 0:
        cv2.rectangle(frame, (center_bar, bar_y_y0),
                      (center_bar + fill_y, bar_y_y0 + bar_h), cy_color, -1)
    else:
        cv2.rectangle(frame, (center_bar - fill_y, bar_y_y0),
                      (center_bar, bar_y_y0 + bar_h), cy_color, -1)
    cv2.line(frame, (center_bar, bar_y_y0), (center_bar, bar_y_y0 + bar_h),
             (200, 200, 200), 1)

    # Labels ± nas barras
    cv2.putText(frame, "-30", (bar_x0, bar_y_y0 + bar_h + 11),
                font, 0.30, (100, 100, 100), 1, cv2.LINE_AA)
    cv2.putText(frame, "0", (center_bar - 4, bar_y_y0 + bar_h + 11),
                font, 0.30, (150, 150, 150), 1, cv2.LINE_AA)
    cv2.putText(frame, "+30", (bar_x0 + bar_w - 22, bar_y_y0 + bar_h + 11),
                font, 0.30, (100, 100, 100), 1, cv2.LINE_AA)


# ─────────────────────────────────────────────
#  ESTADO DO TRACKER
# ─────────────────────────────────────────────
@dataclass
class TrackerState:
    tracking: bool = False
    bbox: Optional[Tuple] = None
    center: Optional[Tuple] = None
    lost_frames: int = 0
    total_frames: int = 0
    fps: float = 0.0
    trail: deque = field(default_factory=lambda: deque(maxlen=cfg.TRAIL_LENGTH))
    start_time: float = field(default_factory=time.time)
    tracker: Optional[object] = None
    mode: str = "IDLE"   # IDLE | SELECT | TRACK | LOST
    speed_px: float = 0.0
    prev_center: Optional[Tuple] = None
    lock_quality: float = 0.0
    detection_boxes: List = field(default_factory=list)

    angle_x_deg: float = 0.0   # grau calculado pelo map_range do eixo X (horizontal)
    angle_y_deg: float = 0.0   # grau calculado pelo map_range do eixo Y (vertical)
    color_target: Optional[str] = None  # nome da cor ativa p/ detecção automática

    def reset(self):
        self.tracking = False
        self.bbox = None
        self.center = None
        self.lost_frames = 0
        self.trail.clear()
        self.tracker = None
        self.mode = "IDLE"
        self.speed_px = 0.0
        self.prev_center = None
        self.lock_quality = 0.0
        self.angle_x_deg = 0.0
        self.angle_y_deg = 0.0
        self.color_target = None


# ─────────────────────────────────────────────
#  FUNÇÕES DE DESENHO (HUD)
# ─────────────────────────────────────────────
def draw_crosshair(frame, cx, cy, size=20, color=(255, 255, 0), thickness=1):
    """Mira estilo drone/militar"""
    # Linhas externas
    cv2.line(frame, (cx - size, cy), (cx - size//3, cy), color, thickness)
    cv2.line(frame, (cx + size//3, cy), (cx + size, cy), color, thickness)
    cv2.line(frame, (cx, cy - size), (cx, cy - size//3), color, thickness)
    cv2.line(frame, (cx, cy + size//3), (cx, cy + size), color, thickness)
    # Círculo central
    cv2.circle(frame, (cx, cy), 4, color, 1)
    cv2.circle(frame, (cx, cy), 12, color, 1)


def draw_tracking_box(frame, bbox, color, state: TrackerState):
    """Caixa de rastreamento com cantos estilizados"""
    x, y, w, h = [int(v) for v in bbox]
    corner = 14  # tamanho do canto

    # Sombra
    shadow_offset = 2
    shadow_color = (0, 50, 0)
    for pts in [
        [(x+shadow_offset, y+shadow_offset), (x+corner+shadow_offset, y+shadow_offset)],
        [(x+shadow_offset, y+shadow_offset), (x+shadow_offset, y+corner+shadow_offset)],
        [(x+w+shadow_offset, y+shadow_offset), (x+w-corner+shadow_offset, y+shadow_offset)],
        [(x+w+shadow_offset, y+shadow_offset), (x+w+shadow_offset, y+corner+shadow_offset)],
        [(x+shadow_offset, y+h+shadow_offset), (x+corner+shadow_offset, y+h+shadow_offset)],
        [(x+shadow_offset, y+h+shadow_offset), (x+shadow_offset, y+h-corner+shadow_offset)],
        [(x+w+shadow_offset, y+h+shadow_offset), (x+w-corner+shadow_offset, y+h+shadow_offset)],
        [(x+w+shadow_offset, y+h+shadow_offset), (x+w+shadow_offset, y+h-corner+shadow_offset)],
    ]:
        cv2.line(frame, pts[0], pts[1], shadow_color, cfg.BOX_THICKNESS)

    # Cantos principais
    corners = [
        [(x, y), (x+corner, y)], [(x, y), (x, y+corner)],
        [(x+w, y), (x+w-corner, y)], [(x+w, y), (x+w, y+corner)],
        [(x, y+h), (x+corner, y+h)], [(x, y+h), (x, y+h-corner)],
        [(x+w, y+h), (x+w-corner, y+h)], [(x+w, y+h), (x+w, y+h-corner)],
    ]
    for pt1, pt2 in corners:
        cv2.line(frame, pt1, pt2, color, cfg.BOX_THICKNESS + 1)

    # Dimensões
    label = f"{w}x{h}px"
    cv2.putText(frame, label, (x, y - 8), cfg.FONT, 0.4, color, 1, cv2.LINE_AA)

    # Crosshair no centro
    cx, cy = x + w // 2, y + h // 2
    draw_crosshair(frame, cx, cy, size=18, color=cfg.COLOR_CROSSHAIR)


def draw_trail(frame, trail):
    """Rastro com fade"""
    pts = list(trail)
    for i in range(1, len(pts)):
        alpha = i / len(pts)
        thickness = max(1, int(alpha * 3))
        brightness = int(alpha * 255)
        color = (0, brightness // 2, brightness)
        cv2.line(frame, pts[i-1], pts[i], color, thickness, cv2.LINE_AA)


def draw_target_lines(frame, cx, cy, frame_w, frame_h):
    """
    Linhas de mira horizontal e vertical que atravessam toda a tela,
    com gap ao redor do crosshair central. Desenhadas em overlay
    semi-transparente para não cobrir o vídeo.
    """
    gap     = cfg.TARGET_LINE_GAP
    color   = cfg.TARGET_LINE_COLOR
    thick   = cfg.TARGET_LINE_THICKNESS
    alpha   = cfg.TARGET_LINE_ALPHA
    offset  = cfg.TARGET_LABEL_OFFSET

    overlay = frame.copy()

    # ── Linha Horizontal ──
    # Segmento esquerdo: da borda até (cx - gap)
    if cx - gap > 0:
        cv2.line(overlay, (0, cy), (cx - gap, cy), color, thick, cv2.LINE_AA)
    # Segmento direito: de (cx + gap) até a borda
    if cx + gap < frame_w:
        cv2.line(overlay, (cx + gap, cy), (frame_w, cy), color, thick, cv2.LINE_AA)

    # ── Linha Vertical ──
    # Segmento superior: do topo até (cy - gap)
    if cy - gap > 0:
        cv2.line(overlay, (cx, 0), (cx, cy - gap), color, thick, cv2.LINE_AA)
    # Segmento inferior: de (cy + gap) até a base
    if cy + gap < frame_h:
        cv2.line(overlay, (cx, cy + gap), (cx, frame_h), color, thick, cv2.LINE_AA)

    # ── Marcadores de escala na linha horizontal ──
    tick_spacing = 60
    tick_h = 5
    for tx in range(0, frame_w, tick_spacing):
        if abs(tx - cx) > gap:
            cv2.line(overlay, (tx, cy - tick_h), (tx, cy + tick_h), color, 1, cv2.LINE_AA)

    # ── Marcadores de escala na linha vertical ──
    for ty in range(0, frame_h, tick_spacing):
        if abs(ty - cy) > gap:
            cv2.line(overlay, (cx - tick_h, ty), (cx + tick_h, ty), color, 1, cv2.LINE_AA)

    # ── Labels de coordenada nas bordas ──
    font      = cfg.FONT
    font_size = 0.38
    font_col  = color

    # Coordenada X (topo da linha vertical)
    lbl_x = f"X:{cx}"
    tw = cv2.getTextSize(lbl_x, font, font_size, 1)[0][0]
    cv2.putText(overlay, lbl_x, (cx - tw // 2, offset + 10),
                font, font_size, font_col, 1, cv2.LINE_AA)

    # Coordenada Y (lado esquerdo da linha horizontal)
    lbl_y = f"Y:{cy}"
    cv2.putText(overlay, lbl_y, (offset, cy - 4),
                font, font_size, font_col, 1, cv2.LINE_AA)

    # Distância ao centro da tela (desvio)
    screen_cx, screen_cy = frame_w // 2, frame_h // 2
    dx = cx - screen_cx
    dy = cy - screen_cy
    lbl_d = f"dX:{dx:+d}  dY:{dy:+d}"
    tw2 = cv2.getTextSize(lbl_d, font, font_size, 1)[0][0]
    # Exibir no canto superior direito, próximo à linha vertical
    cv2.putText(overlay, lbl_d, (frame_w - tw2 - offset, cy - 4),
                font, font_size, font_col, 1, cv2.LINE_AA)

    # ── Blend transparente ──
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    # ── Ponto de interseção destacado (sobre o blend) ──
    cv2.circle(frame, (cx, cy), 3, (255, 255, 255), -1)
    cv2.circle(frame, (cx, cy), 6, color, 1, cv2.LINE_AA)


def draw_ruler_right(frame, frame_w, frame_h):
    """
    Régua de pitch (elevação) na lateral DIREITA da tela.
    Centro = 0°, sobe até +30°, desce até -30°.
    Ficatick de escala a cada 10°, com marcas intermediárias a cada 5°.
    Painel semi-transparente fixo — não move com o alvo.
    """
    degrees   = [-30, -20, -10, 0, 10, 20, 30]
    rul_w     = cfg.RULER_RIGHT_WIDTH
    font      = cfg.FONT
    alpha     = cfg.RULER_ALPHA

    # Área útil da régua (descontando HUD inferior ~70px)
    hud_bottom = 70
    margin_top = 10
    area_top   = margin_top
    area_bot   = frame_h - hud_bottom - margin_top
    area_h     = area_bot - area_top

    # Coordenada X da borda da régua
    rx = frame_w - rul_w

    # Fundo semi-transparente
    overlay = frame.copy()
    cv2.rectangle(overlay, (rx, area_top), (frame_w, area_bot), (8, 18, 8), -1)
    cv2.addWeighted(overlay, 1.0 - alpha, frame, alpha, 0, frame)

    # Linha central da régua (borda esquerda do painel)
    cv2.line(frame, (rx, area_top), (rx, area_bot), cfg.RULER_COLOR, 1, cv2.LINE_AA)

    # Mapear graus → pixel  (0° = centro, +30° = topo, -30° = base)
    def deg_to_y(deg):
        # +30 → area_top, -30 → area_bot, 0 → centro
        return int(area_top + (30 - deg) / 60 * area_h)

    # Marcas intermediárias a cada 5°
    for deg5 in range(-30, 31, 5):
        if deg5 % 10 == 0:
            continue
        py = deg_to_y(deg5)
        cv2.line(frame, (rx, py), (rx + 8, py), (80, 120, 80), 1, cv2.LINE_AA)

    # Marcas principais a cada 10°
    for deg in degrees:
        py = deg_to_y(deg)

        # Cor diferenciada
        if deg == 0:
            color = cfg.RULER_COLOR_ZERO
            tick_len = 18
            lw = 2
        elif deg < 0:
            color = cfg.RULER_COLOR_NEG
            tick_len = 14
            lw = 1
        else:
            color = cfg.RULER_COLOR
            tick_len = 14
            lw = 1

        # Tick horizontal
        cv2.line(frame, (rx, py), (rx + tick_len, py), color, lw, cv2.LINE_AA)

        # Label do grau
        label = f"{deg:+d}" if deg != 0 else " 0"
        lbl_x = rx + tick_len + 3
        lbl_y = py + 4
        cv2.putText(frame, label, (lbl_x, lbl_y),
                    font, 0.36, color, 1, cv2.LINE_AA)

    # Título da régua (rotacionado com putText vertical simulado)
    title = "PITCH"
    cv2.putText(frame, title, (rx + 2, area_top - 2),
                font, 0.33, cfg.RULER_COLOR_ZERO, 1, cv2.LINE_AA)

    # Seta indicando sentido positivo
    arrow_y = deg_to_y(15)
    cv2.arrowedLine(frame, (rx + 4, deg_to_y(5)), (rx + 4, deg_to_y(25)),
                    cfg.RULER_COLOR, 1, cv2.LINE_AA, tipLength=0.25)


def draw_ruler_top(frame, frame_w, frame_h):
    """
    Régua de azimute/roll no TOPO da tela — horizontal.
    Centro = 0°, esquerda até -30°, direita até +30°.
    Painel semi-transparente fixo — não move com o alvo.
    """
    degrees   = [-30, -20, -10, 0, 10, 20, 30]
    rul_h     = cfg.RULER_TOP_HEIGHT
    font      = cfg.FONT
    alpha     = cfg.RULER_ALPHA

    # Área útil: da borda esquerda até a direita (descontando régua direita)
    margin_left  = 10
    margin_right = cfg.RULER_RIGHT_WIDTH + 10
    area_left    = margin_left
    area_right   = frame_w - margin_right
    area_w       = area_right - area_left

    # Coordenada Y base da régua
    ry = rul_h

    # Fundo semi-transparente
    overlay = frame.copy()
    cv2.rectangle(overlay, (area_left, 0), (area_right, ry), (8, 18, 8), -1)
    cv2.addWeighted(overlay, 1.0 - alpha, frame, alpha, 0, frame)

    # Linha base da régua (borda inferior do painel)
    cv2.line(frame, (area_left, ry), (area_right, ry), cfg.RULER_COLOR, 1, cv2.LINE_AA)

    # Mapear graus → pixel  (-30° = esquerda, 0° = centro, +30° = direita)
    def deg_to_x(deg):
        return int(area_left + (deg + 30) / 60 * area_w)

    # Marcas intermediárias a cada 5°
    for deg5 in range(-30, 31, 5):
        if deg5 % 10 == 0:
            continue
        px = deg_to_x(deg5)
        cv2.line(frame, (px, ry), (px, ry - 8), (80, 120, 80), 1, cv2.LINE_AA)

    # Marcas principais a cada 10°
    for deg in degrees:
        px = deg_to_x(deg)

        if deg == 0:
            color    = cfg.RULER_COLOR_ZERO
            tick_len = 20
            lw       = 2
        elif deg < 0:
            color    = cfg.RULER_COLOR_NEG
            tick_len = 14
            lw       = 1
        else:
            color    = cfg.RULER_COLOR
            tick_len = 14
            lw       = 1

        # Tick vertical (desce da linha base)
        cv2.line(frame, (px, ry), (px, ry - tick_len), color, lw, cv2.LINE_AA)

        # Label centralizado abaixo do tick
        label = f"{deg:+d}" if deg != 0 else " 0"
        tw = cv2.getTextSize(label, font, 0.36, 1)[0][0]
        cv2.putText(frame, label, (px - tw // 2, ry - tick_len - 3),
                    font, 0.36, color, 1, cv2.LINE_AA)

    # Título
    cv2.putText(frame, "YAW / ROLL", (area_left, ry - 28),
                font, 0.33, cfg.RULER_COLOR_ZERO, 1, cv2.LINE_AA)

    # Seta indicando sentido positivo (direita)
    center_x = deg_to_x(0)
    cv2.arrowedLine(frame, (deg_to_x(-8), ry - 4), (deg_to_x(8), ry - 4),
                    cfg.RULER_COLOR, 1, cv2.LINE_AA, tipLength=0.2)


def detect_color_bbox(frame, color_name: str):
    """
    Detecta o maior blob da cor especificada no frame via HSV.
    Retorna (x, y, w, h) do maior contorno ou None.
    """
    info = cfg.COLOR_TARGETS.get(color_name)
    if info is None:
        return None

    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

    for (lo, hi) in info["ranges"]:
        m = cv2.inRange(hsv, np.array(lo), np.array(hi))
        mask = cv2.bitwise_or(mask, m)

    # Morfologia para limpar ruído
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < cfg.MIN_CONTOUR_AREA:
        return None

    return cv2.boundingRect(largest)


# ── Geometria do botão 2×2 (calculada uma vez) ──────────────────
_BTN_W   = 130   # largura total do botão
_BTN_H   = 50    # altura total do botão (cabe no rodapé de 70px)
_BTN_PAD = 10    # margem interna da célula
_LABEL_H = 14    # altura da faixa de label abaixo das células

def _color_btn_origin(frame_w, frame_h):
    """Canto superior-esquerdo do botão 2×2 no rodapé."""
    ctrl_y = frame_h - 70
    # Posicionar à direita do último controle de texto, centralizado verticalmente
    bx = frame_w // 2 - _BTN_W // 2 + 160   # desloca para não colidir
    by = ctrl_y + (70 - _BTN_H) // 2
    return bx, by


def get_color_btn_rects(frame_w, frame_h):
    """
    Retorna dict {nome: (x1,y1,x2,y2)} de cada célula do botão 2×2.
    Layout:
        [ AZUL   | VERMELHO ]
        [ AMARELO|  BRANCO  ]
    """
    bx, by = _color_btn_origin(frame_w, frame_h)
    hw = _BTN_W // 2
    hh = (_BTN_H - _LABEL_H) // 2
    order = cfg.COLOR_BTN_ORDER
    rects = {}
    positions = [
        (bx,      by,      bx + hw,       by + hh),        # AZUL
        (bx + hw, by,      bx + _BTN_W,   by + hh),        # VERMELHO
        (bx,      by + hh, bx + hw,       by + hh * 2),    # AMARELO
        (bx + hw, by + hh, bx + _BTN_W,   by + hh * 2),    # BRANCO
    ]
    for name, rect in zip(order, positions):
        rects[name] = rect
    return rects


def draw_color_buttons(frame, frame_w, frame_h, active_color: Optional[str]):
    """
    Desenha o botão 2×2 de seleção de cor no rodapé.
    A célula ativa recebe borda e brilho extras.
    """
    bx, by = _color_btn_origin(frame_w, frame_h)
    rects  = get_color_btn_rects(frame_w, frame_h)
    order  = cfg.COLOR_BTN_ORDER
    font   = cfg.FONT

    # Fundo do botão inteiro
    overlay = frame.copy()
    cv2.rectangle(overlay, (bx - 2, by - 2),
                  (bx + _BTN_W + 2, by + _BTN_H + 2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

    for name in order:
        x1, y1, x2, y2 = rects[name]
        bgr = cfg.COLOR_TARGETS[name]["bgr"]

        # Preencher célula com a cor (semi-transparente)
        cell_overlay = frame.copy()
        cv2.rectangle(cell_overlay, (x1, y1), (x2, y2), bgr, -1)
        cv2.addWeighted(cell_overlay, 0.55, frame, 0.45, 0, frame)

        # Borda da célula
        is_active = (name == active_color)
        border_col  = (255, 255, 255) if is_active else (80, 80, 80)
        border_thick = 2 if is_active else 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, border_thick)

        # Ícone de "lock" na célula ativa (círculo + check)
        if is_active:
            ccx = (x1 + x2) // 2
            ccy = (y1 + y2) // 2
            cv2.circle(frame, (ccx, ccy), 10, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.line(frame,
                     (ccx - 5, ccy), (ccx - 1, ccy + 5),
                     (255, 255, 255), 2, cv2.LINE_AA)
            cv2.line(frame,
                     (ccx - 1, ccy + 5), (ccx + 6, ccy - 5),
                     (255, 255, 255), 2, cv2.LINE_AA)

        # Nome da cor (pequeno, no topo da célula)
        tw = cv2.getTextSize(name, font, 0.30, 1)[0][0]
        cv2.putText(frame, name, (x1 + (x2 - x1 - tw) // 2, y1 + 10),
                    font, 0.30,
                    (0, 0, 0) if name != "BRANCO" else (80, 80, 80),
                    1, cv2.LINE_AA)

    # Label abaixo do botão
    lbl = "COR ALVO" if active_color is None else f"ALVO: {active_color}"
    lbl_col = (180, 180, 180) if active_color is None else (0, 255, 200)
    tw = cv2.getTextSize(lbl, font, 0.36, 1)[0][0]
    cv2.putText(frame, lbl,
                (bx + (_BTN_W - tw) // 2, by + _BTN_H - 2),
                font, 0.36, lbl_col, 1, cv2.LINE_AA)

    # Borda externa do botão completo
    border = (0, 255, 200) if active_color else (80, 80, 80)
    cv2.rectangle(frame, (bx - 2, by - 2),
                  (bx + _BTN_W + 2, by + _BTN_H - _LABEL_H + 2), border, 1)


def draw_hud(frame, state: TrackerState, w, h):
    """HUD principal com overlay semi-transparente"""
    overlay = frame.copy()
    
    # Painel superior esquerdo
    panel_h = 130
    panel_w = 280
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (10, 15, 10), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Título
    cv2.putText(frame, "DRONE TRACKER v1.0", (10, 22),
                cfg.FONT, cfg.FONT_SMALL, cfg.COLOR_HUD, 1, cv2.LINE_AA)
    cv2.line(frame, (10, 28), (panel_w - 10, 28), cfg.COLOR_HUD, 1)

    # Modo
    mode_colors = {
        "IDLE": (150, 150, 150),
        "SELECT": (0, 200, 255),
        "TRACK": (0, 255, 100),
        "LOST": (0, 0, 255),
    }
    mode_color = mode_colors.get(state.mode, cfg.COLOR_HUD)
    cv2.putText(frame, f"MODO: {state.mode}", (10, 50),
                cfg.FONT, cfg.FONT_SMALL, mode_color, 1, cv2.LINE_AA)

    # FPS
    fps_color = (0, 255, 0) if state.fps >= 25 else (0, 165, 255)
    cv2.putText(frame, f"FPS:  {state.fps:.1f}", (10, 70),
                cfg.FONT, cfg.FONT_SMALL, fps_color, 1, cv2.LINE_AA)

    # Posição e velocidade
    if state.center:
        cx, cy = state.center
        cv2.putText(frame, f"POS:  X={cx}  Y={cy}", (10, 90),
                    cfg.FONT, cfg.FONT_SMALL, cfg.COLOR_INFO, 1, cv2.LINE_AA)
        cv2.putText(frame, f"VEL:  {state.speed_px:.1f} px/frame", (10, 110),
                    cfg.FONT, cfg.FONT_SMALL, cfg.COLOR_INFO, 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "POS:  --", (10, 90),
                    cfg.FONT, cfg.FONT_SMALL, cfg.COLOR_INFO, 1, cv2.LINE_AA)

    # Barra de qualidade de lock
    if state.tracking:
        bar_x, bar_y = 10, 120
        bar_w = panel_w - 20
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 8), (30, 30, 30), -1)
        fill = int(state.lock_quality * bar_w)
        lock_color = (0, 255, 0) if state.lock_quality > 0.6 else (0, 165, 255)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + 8), lock_color, -1)
        cv2.putText(frame, f"LOCK {int(state.lock_quality*100)}%", (bar_x + bar_w + 5, bar_y + 8),
                    cfg.FONT, 0.38, lock_color, 1, cv2.LINE_AA)

    # Painel inferior - controles
    ctrl_y = h - 70
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, ctrl_y), (w, h), (10, 10, 15), -1)
    cv2.addWeighted(overlay2, 0.65, frame, 0.35, 0, frame)
    cv2.line(frame, (0, ctrl_y), (w, ctrl_y), cfg.COLOR_HUD, 1)

    controls = [
        ("[SPACE] Selecionar alvo", 15),
        ("[R] Reset tracker",       220),
        ("[T] Trocar algoritmo",    390),
        ("[L] Linhas de mira",      560),
        ("[M] Detecção auto",       720),
        ("[Q/ESC] Sair",           880),
    ]
    for text, x in controls:
        cv2.putText(frame, text, (x, ctrl_y + 22),
                    cfg.FONT, 0.42, cfg.COLOR_INFO, 1, cv2.LINE_AA)

    # Algoritmo atual
    cv2.putText(frame, f"Tracker: {cfg.TRACKER_TYPE}", (w - 190, ctrl_y + 22),
                cfg.FONT, 0.45, cfg.COLOR_HUD, 1, cv2.LINE_AA)

    # Status linhas de mira
    lines_status = "ON" if cfg.TARGET_LINES else "OFF"
    lines_color  = (0, 220, 255) if cfg.TARGET_LINES else (80, 80, 80)
    cv2.putText(frame, f"Mira: {lines_status}", (w - 190, ctrl_y + 44),
                cfg.FONT, 0.42, lines_color, 1, cv2.LINE_AA)

    # Frame count
    elapsed = time.time() - state.start_time
    cv2.putText(frame, f"T: {elapsed:.1f}s  F: {state.total_frames}",
                (w - 190, ctrl_y + 50), cfg.FONT, 0.42, (100, 100, 100), 1, cv2.LINE_AA)

    # Borda da tela
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), cfg.COLOR_HUD, 1)

    # Aviso de alvo perdido
    if state.mode == "LOST":
        pulse = int((np.sin(time.time() * 6) + 1) * 127)
        alert_color = (0, 0, pulse)
        cv2.putText(frame, "! ALVO PERDIDO !", (w//2 - 110, 60),
                    cfg.FONT, 0.9, alert_color, 2, cv2.LINE_AA)

    # Instrução inicial
    if state.mode == "IDLE":
        msg = "Pressione ESPACO para selecionar o alvo com o mouse"
        tw = cv2.getTextSize(msg, cfg.FONT, cfg.FONT_SMALL, 1)[0][0]
        cv2.putText(frame, msg, (w//2 - tw//2, h//2),
                    cfg.FONT, cfg.FONT_SMALL, cfg.COLOR_HUD, 1, cv2.LINE_AA)


def draw_motion_detections(frame, boxes):
    """Destaca objetos detectados por movimento"""
    for (x, y, bw, bh) in boxes:
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 150, 255), 1)
        cv2.putText(frame, "MOV", (x, y - 4), cfg.FONT, 0.38, (0, 150, 255), 1)


# ─────────────────────────────────────────────
#  DETECÇÃO DE MOVIMENTO (modo automático)
# ─────────────────────────────────────────────
class MotionDetector:
    def __init__(self):
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=cfg.MOTION_HISTORY,
            varThreshold=40,
            detectShadows=False
        )
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect(self, frame):
        mask = self.bg_sub.apply(frame)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.dilate(mask, self.kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if cfg.MIN_CONTOUR_AREA < area < cfg.MAX_CONTOUR_AREA:
                boxes.append(cv2.boundingRect(cnt))

        # Ordenar pelo maior
        boxes.sort(key=lambda b: b[2]*b[3], reverse=True)
        return boxes[:5]


# ─────────────────────────────────────────────
#  SELEÇÃO COM MOUSE
# ─────────────────────────────────────────────
class ROISelector:
    def __init__(self):
        self.selecting = False
        self.start = None
        self.end = None
        self.done = False
        self.bbox = None

    def mouse_cb(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.selecting = True
            self.start = (x, y)
            self.end = (x, y)
            self.done = False
        elif event == cv2.EVENT_MOUSEMOVE and self.selecting:
            self.end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.selecting:
            self.selecting = False
            self.done = True
            x1, y1 = self.start
            x2, y2 = self.end
            x1, x2 = sorted([x1, x2])
            y1, y2 = sorted([y1, y2])
            w, h = x2 - x1, y2 - y1
            if w > 10 and h > 10:
                self.bbox = (x1, y1, w, h)

    def draw(self, frame):
        if self.selecting and self.start and self.end:
            x1, y1 = self.start
            x2, y2 = self.end
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, "Solte para confirmar", (x1, y1 - 8),
                        cfg.FONT, 0.5, (0, 255, 255), 1)


# ─────────────────────────────────────────────
#  LOOP PRINCIPAL
# ─────────────────────────────────────────────
def create_tracker():
    create_fn = cfg.TRACKER_ALGORITHMS.get(cfg.TRACKER_TYPE)
    if create_fn is None:
        print(f"[ERRO] Tracker '{cfg.TRACKER_TYPE}' não disponível.")
        sys.exit(1)
    return create_fn()


def main():
    print("=" * 55)
    print("  🚁  DRONE TRACKER  |  OpenCV + Python  |  Windows")
    print("=" * 55)
    print(f"  Câmera ID : {cfg.CAMERA_ID}")
    print(f"  Algoritmo : {cfg.TRACKER_TYPE}")
    print(f"  Resolução : {cfg.FRAME_WIDTH}x{cfg.FRAME_HEIGHT}")
    print("=" * 55)

    # Inicializar câmera
    cap = cv2.VideoCapture(cfg.CAMERA_ID, cv2.CAP_DSHOW)   # CAP_DSHOW = melhor no Windows
    if not cap.isOpened():
        print("[ERRO] Não foi possível acessar a câmera.")
        print("       Verifique se outra aplicação está usando-a.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  cfg.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          cfg.FPS_TARGET)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Resolução real: {actual_w}x{actual_h}")
    print("  Janela aberta. Pressione ESPAÇO para selecionar alvo.\n")

    # Setup
    state    = TrackerState()
    selector = ROISelector()
    motion   = MotionDetector()
    auto_detect  = False
    select_mode  = False
    active_color: Optional[str] = None

    # ── Serial (Arduino) ──────────────────────────────────────────
    serial_sender = None
    if SERIAL_AVAILABLE:
        serial_sender = SerialSender(port='COM3', baud=9600)
        serial_sender.connect()   # tenta autodetectar o Arduino
        if not serial_sender.connected:
            print("[Serial] Arduino não encontrado. Continuando sem servo.")
            serial_sender = None   # cor selecionada no botão

    window_name = "Drone Tracker"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, actual_w, actual_h)

    # ── Mouse callback unificado ─────────────────────────────────
    def mouse_cb(event, x, y, flags, param):
        nonlocal active_color, select_mode



        # 1) Clique nos botões de cor (rodapé)
        if event == cv2.EVENT_LBUTTONDOWN:
            rects = get_color_btn_rects(actual_w, actual_h)
            for name, (x1, y1, x2, y2) in rects.items():
                if x1 <= x <= x2 and y1 <= y <= y2:
                    if active_color == name:
                        # Desligar se clicar na mesma cor
                        active_color = None
                        state.reset()
                        print(f"[INFO] Color target desativado.")
                    else:
                        active_color = name
                        state.reset()
                        state.color_target = name
                        select_mode = False
                        print(f"[INFO] Color target: {name}")
                    return   # consumido pelo botão, não propagar

        # 2) Seleção manual com mouse (ROI)
        selector.mouse_cb(event, x, y, flags, param)

    cv2.setMouseCallback(window_name, mouse_cb)

    fps_timer = time.time()
    fps_frames = 0
    algo_list = list(cfg.TRACKER_ALGORITHMS.keys())
    algo_idx = algo_list.index(cfg.TRACKER_TYPE)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[AVISO] Frame não capturado. Tentando novamente...")
            time.sleep(0.1)
            continue

        state.total_frames += 1
        fps_frames += 1
        now = time.time()
        if now - fps_timer >= 0.5:
            state.fps = fps_frames / (now - fps_timer)
            fps_frames = 0
            fps_timer = now

        # Detecção automática de movimento
        if auto_detect and not state.tracking:
            state.detection_boxes = motion.detect(frame)
            draw_motion_detections(frame, state.detection_boxes)
        else:
            state.detection_boxes = []

        # ── Detecção por cor (color target) ──
        if active_color and not state.tracking:
            bbox_c = detect_color_bbox(frame, active_color)
            if bbox_c:
                print(f"[INFO] Objeto {active_color} detectado — iniciando tracker.")
                state.tracker = create_tracker()
                state.tracker.init(frame, bbox_c)
                state.tracking = True
                state.color_target = active_color
                state.mode = "TRACK"

        # ── Lógica de tracking ──
        if state.tracking and state.tracker:
            ok, bbox = state.tracker.update(frame)
            if ok:
                state.bbox = bbox
                cx = int(bbox[0] + bbox[2] / 2)
                cy = int(bbox[1] + bbox[3] / 2)
                state.center = (cx, cy)
                state.trail.append((cx, cy))
                state.mode = "TRACK"
                state.lost_frames = 0

                # Velocidade
                if state.prev_center:
                    dx = cx - state.prev_center[0]
                    dy = cy - state.prev_center[1]
                    state.speed_px = np.sqrt(dx*dx + dy*dy)
                state.prev_center = (cx, cy)

                # Lock quality simulado (baseado na estabilidade)
                state.lock_quality = max(0.0, min(1.0, 1.0 - state.speed_px / 80))

                # Map range pixel → graus
                state.angle_x_deg, state.angle_y_deg = pixel_to_degrees(cx, cy)

                # Envia ângulos ao Arduino via serial
                if serial_sender and serial_sender.connected:
                    serial_sender.send_angles(state.angle_x_deg, state.angle_y_deg)

                draw_trail(frame, state.trail)
                draw_tracking_box(frame, bbox, cfg.COLOR_TARGET, state)

                # Linhas de mira horizontal + vertical sobre o alvo
                if cfg.TARGET_LINES:
                    draw_target_lines(frame, cx, cy, actual_w, actual_h)
            else:
                state.lost_frames += 1
                state.mode = "LOST"
                state.lock_quality = 0.0
                if state.lost_frames > 60:
                    print("[INFO] Alvo perdido por 60 frames. Resetando...")
                    # Se estava em color mode, volta a buscar (não limpa active_color)
                    saved_color = active_color
                    state.reset()
                    active_color = saved_color
                    state.color_target = saved_color

        # Seleção com mouse
        if select_mode:
            state.mode = "SELECT"
            selector.draw(frame)
            if selector.done and selector.bbox:
                print(f"[INFO] Iniciando tracking em {selector.bbox}")
                state.tracker = create_tracker()
                state.tracker.init(frame, selector.bbox)
                state.tracking = True
                selector.done = False
                selector.bbox = None
                select_mode = False

        # HUD
        draw_hud(frame, state, actual_w, actual_h)

        # Botão de cor no rodapé
        draw_color_buttons(frame, actual_w, actual_h, active_color)

        # Réguas de ângulo fixas (pitch lateral direita + yaw/roll no topo)
        draw_ruler_right(frame, actual_w, actual_h)
        draw_ruler_top(frame, actual_w, actual_h)

        # Painel de ângulos calculados (map_range) — canto superior direito
        draw_angle_display(frame, state.angle_x_deg, state.angle_y_deg, actual_w)

        cv2.imshow(window_name, frame)

        # ── Teclas ──
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):   # Q ou ESC
            break

        elif key == ord(' '):       # Selecionar alvo
            select_mode  = True
            active_color = None
            selector.done = False
            selector.bbox = None
            state.reset()
            print("[INFO] Clique e arraste para selecionar o alvo.")

        elif key == ord('r'):       # Reset
            state.reset()
            select_mode  = False
            active_color = None
            print("[INFO] Tracker resetado.")

        elif key == ord('t'):       # Trocar algoritmo
            algo_idx = (algo_idx + 1) % len(algo_list)
            cfg.TRACKER_TYPE = algo_list[algo_idx]
            print(f"[INFO] Algoritmo trocado para: {cfg.TRACKER_TYPE}")
            if state.tracking:
                # Reiniciar com novo algoritmo
                old_bbox = state.bbox
                state.reset()
                if old_bbox:
                    state.tracker = create_tracker()
                    state.tracker.init(frame, old_bbox)
                    state.tracking = True

        elif key == ord('m'):       # Detecção automática
            auto_detect = not auto_detect
            status = "ATIVADA" if auto_detect else "DESATIVADA"
            print(f"[INFO] Detecção automática de movimento: {status}")

        elif key == ord('l'):       # Toggle linhas de mira
            cfg.TARGET_LINES = not cfg.TARGET_LINES
            status = "ATIVADAS" if cfg.TARGET_LINES else "DESATIVADAS"
            print(f"[INFO] Linhas de mira: {status}")

        elif key == ord('s') and state.detection_boxes:
            # Selecionar maior objeto detectado automaticamente
            bbox = state.detection_boxes[0]
            print(f"[INFO] Auto-selecionando maior objeto: {bbox}")
            state.tracker = create_tracker()
            state.tracker.init(frame, bbox)
            state.tracking = True
            state.mode = "TRACK"

    cap.release()
    cv2.destroyAllWindows()
    if serial_sender:
        serial_sender.disconnect()
    print("\n[INFO] Drone Tracker encerrado.")


if __name__ == "__main__":
    main()
