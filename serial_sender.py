"""
serial_sender.py
Módulo auxiliar: envia angle_x e angle_y via porta serial para o Arduino.
Integre chamando send_angles() dentro do loop principal do drone_tracker.py
"""

import serial
import serial.tools.list_ports
import time
import threading


class SerialSender:
    """
    Gerencia a conexão serial com o Arduino e envia ângulos de forma
    não-bloqueante (thread separada) para não atrasar o loop de vídeo.
    """

    def __init__(self, port: str = None, baud: int = 9600, timeout: float = 1.0):
        self.port    = port
        self.baud    = baud
        self.timeout = timeout
        self.ser: serial.Serial = None
        self.connected = False
        self._lock = threading.Lock()

    # ── Descoberta automática de porta ─────────────────────────────
    @staticmethod
    def find_arduino_port() -> str | None:
        """
        Varre as portas seriais disponíveis e retorna a primeira que
        parece ser um Arduino (CH340, CH341, ATmega, Uno, Nano).
        """
        keywords = ["arduino", "ch340", "ch341", "atmega", "uno", "nano", "usb serial"]
        for port in serial.tools.list_ports.comports():
            desc = (port.description + port.manufacturer if port.manufacturer else port.description).lower()
            if any(kw in desc for kw in keywords):
                print(f"[Serial] Arduino encontrado: {port.device} — {port.description}")
                return port.device
        return None

    # ── Conexão ────────────────────────────────────────────────────
    def connect(self, port: str = None) -> bool:
        target = port or self.port or self.find_arduino_port()
        if not target:
            print("[Serial] AVISO: nenhuma porta Arduino detectada.")
            print("[Serial] Defina manualmente: SerialSender(port='COM3')")
            return False
        try:
            self.ser = serial.Serial(target, self.baud, timeout=self.timeout)
            time.sleep(2.0)   # aguardar reset do Arduino após conexão
            self.connected = True
            print(f"[Serial] Conectado em {target} @ {self.baud} baud")
            return True
        except serial.SerialException as e:
            print(f"[Serial] Erro ao conectar em {target}: {e}")
            self.connected = False
            return False

    def disconnect(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
        self.connected = False
        print("[Serial] Desconectado.")

    # ── Envio ───────────────────────────────────────────────────────
    def send_angles(self, angle_x: float, angle_y: float):
        """
        Envia uma linha com o formato:  X12.50Y-08.30\n
        Chame dentro do loop de vídeo (já usa lock para thread-safety).
        """
        if not self.connected or not self.ser:
            return
        msg = f"X{angle_x:.2f}Y{angle_y:.2f}\n"
        try:
            with self._lock:
                self.ser.write(msg.encode("ascii"))
        except serial.SerialException as e:
            print(f"[Serial] Erro ao enviar: {e}")
            self.connected = False

    # ── Context manager (with) ──────────────────────────────────────
    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.disconnect()


# ── Exemplo de uso isolado ──────────────────────────────────────────
if __name__ == "__main__":
    sender = SerialSender(baud=9600)
    if sender.connect():
        print("Enviando ângulos de teste por 5 segundos...")
        for i in range(50):
            ax = (i % 61) - 30.0   # -30 → +30
            ay = ((i * 2) % 61) - 30.0
            sender.send_angles(ax, ay)
            print(f"  → X={ax:+.2f}  Y={ay:+.2f}")
            time.sleep(0.1)
        sender.disconnect()
