/*
 * drone_tracker_servo_nano.ino
 * Versao simplificada e robusta para Arduino Nano
 * 
 * Recebe: "X12.50Y-08.30\n"
 * X = angulo horizontal (Pan)  -30 a +30
 * Y = angulo vertical   (Tilt) -30 a +30
 * 
 * Servo Pan  → pino D9
 * Servo Tilt → pino D10
 */

#include <Servo.h>

Servo servoPan;
Servo servoTilt;

void setup() {
  Serial.begin(9600);
  servoPan.attach(9);
  servoTilt.attach(10);
  servoPan.write(90);
  servoTilt.write(90);
  Serial.println("READY");
}

// Converte -30..+30 para 0..180
int toServo(float ang) {
  float grau = 90.0 + (ang / 30.0) * 80.0;
  if (grau < 10)  grau = 10;
  if (grau > 170) grau = 170;
  return (int)grau;
}

void loop() {
  if (Serial.available() > 0) {
    String msg = Serial.readStringUntil('\n');
    msg.trim();

    // Localiza X e Y na string
    int xi = msg.indexOf('X');
    int yi = msg.indexOf('Y');

    if (xi >= 0 && yi > xi) {
      float ax = msg.substring(xi + 1, yi).toFloat();
      float ay = msg.substring(yi + 1).toFloat();

      int panGrau  = toServo(ax);
      int tiltGrau = toServo(ay);

      servoPan.write(panGrau);
      servoTilt.write(tiltGrau);

      Serial.print("PAN=");
      Serial.print(panGrau);
      Serial.print(" TILT=");
      Serial.println(tiltGrau);
    }
  }
}
