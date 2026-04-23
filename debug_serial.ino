/*
 * debug_serial.ino
 * Carregue este sketch no Arduino Nano.
 * Abra o Serial Monitor (9600 baud) e rode python teste_servo.py
 * para ver exatamente o que o Arduino esta recebendo.
 * 
 * NAO precisa de servo conectado para este teste.
 */

#include <Servo.h>

Servo servoPan;
Servo servoTilt;

String inputBuffer = "";

void setup() {
  Serial.begin(57600);
  Serial.println("=== DEBUG SERIAL INICIADO ===");
  Serial.println("Aguardando dados do Python...");

  servoPan.attach(9);
  servoTilt.attach(10);
  servoPan.write(90);
  servoTilt.write(90);
  Serial.println("Servos iniciados em 90 graus");
}

bool parseMessage(String msg, float &outX, float &outY) {
  int xi = msg.indexOf('X');
  int yi = msg.indexOf('Y');
  if (xi < 0 || yi < 0 || yi <= xi) return false;
  outX = msg.substring(xi + 1, yi).toFloat();
  outY = msg.substring(yi + 1).toFloat();
  return true;
}

void loop() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();

    if (c == '\n') {
      inputBuffer.trim();

      Serial.print("RECEBIDO RAW: [");
      Serial.print(inputBuffer);
      Serial.println("]");

      if (inputBuffer.length() > 0) {
        float ax = 0.0, ay = 0.0;

        if (parseMessage(inputBuffer, ax, ay)) {
          // Converte -30..+30 para 0..180
          int panGrau  = constrain(90 + (int)(ax / 30.0 * 80), 10, 170);
          int tiltGrau = constrain(90 + (int)(ay / 30.0 * 80), 10, 170);

          Serial.print("  X="); Serial.print(ax);
          Serial.print("  Y="); Serial.print(ay);
          Serial.print("  → Pan="); Serial.print(panGrau);
          Serial.print(" graus  Tilt="); Serial.print(tiltGrau);
          Serial.println(" graus");

          servoPan.write(panGrau);
          servoTilt.write(tiltGrau);

          Serial.println("  Servo.write() executado!");
        } else {
          Serial.println("  ERRO: nao conseguiu fazer parse da mensagem!");
        }
      }
      inputBuffer = "";

    } else {
      inputBuffer += c;
      if (inputBuffer.length() > 64) {
        Serial.println("BUFFER OVERFLOW - limpando");
        inputBuffer = "";
      }
    }
  }
}
