"""
diagnostico_serial.py
Rode este script para ver todas as portas seriais disponíveis no Windows.
"""

import sys

try:
    import serial.tools.list_ports
except ImportError:
    print("[ERRO] pyserial nao instalado.")
    print("       Rode: pip install pyserial")
    sys.exit(1)

import serial

print("=" * 50)
print("  DIAGNOSTICO SERIAL")
print("=" * 50)

portas = list(serial.tools.list_ports.comports())

if not portas:
    print("\n NENHUMA porta serial encontrada!")
    print("\n Possiveis causas:")
    print("  1. Cabo USB com defeito (use um cabo de dados, nao so de carga)")
    print("  2. Driver CH340 nao instalado")
    print("  3. Arduino nao reconhecido pelo Windows")
    print("\n Solucao: Abra o Gerenciador de Dispositivos do Windows")
    print("          e veja se aparece algum dispositivo com ! amarelo")
else:
    print(f"\n {len(portas)} porta(s) encontrada(s):\n")
    for p in portas:
        print(f"  Porta      : {p.device}")
        print(f"  Descricao  : {p.description}")
        print(f"  Fabricante : {p.manufacturer}")
        print(f"  HWID       : {p.hwid}")
        print("-" * 40)

print("\n Testando abertura direta na COM3...")
try:
    s = serial.Serial("COM3", 9600, timeout=2)
    print("  COM3 abriu com SUCESSO!")
    s.close()
    print("  COM3 fechada.")
except serial.SerialException as e:
    print(f"  FALHOU: {e}")
    print("\n  Verifique se:")
    print("  - O Arduino IDE esta fechado (ele trava a porta)")
    print("  - O Serial Monitor do Arduino IDE esta fechado")
    print("  - Nenhum outro programa esta usando a COM3")

print("\n" + "=" * 50)
input("Pressione ENTER para sair...")
