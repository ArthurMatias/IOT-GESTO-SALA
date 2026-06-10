// Pinos
const int motorPin = 25;      // PWM para o transistor/driver
const int botaoLiga = 18;
const int botaoDesliga = 19;

// Configuração PWM do ESP32
const int canalPWM = 0;
const int freqPWM = 5000;
const int resolucaoPWM = 8;   // 0 a 255

int velocidade = 0;

// Escreve o duty no PWM do motor (compatível com o core ESP32 2.x e 3.x)
void escreverPWM(int duty) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(motorPin, duty);     // core 3.x usa o PINO
#else
  ledcWrite(canalPWM, duty);     // core 2.x usa o CANAL
#endif
}

void setup() {
  pinMode(botaoLiga, INPUT_PULLUP);
  pinMode(botaoDesliga, INPUT_PULLUP);

  // Configura o PWM (compatível com o core ESP32 2.x e 3.x)
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(motorPin, freqPWM, resolucaoPWM);   // core 3.x: pino + freq + resolução
#else
  ledcSetup(canalPWM, freqPWM, resolucaoPWM);    // core 2.x
  ledcAttachPin(motorPin, canalPWM);
#endif

  escreverPWM(0);
}

void loop() {

  // Liga o motor
  if (digitalRead(botaoLiga) == LOW) {
    velocidade = 255;
    escreverPWM(velocidade);
    delay(200);
  }

  // Desliga lentamente
  if (digitalRead(botaoDesliga) == LOW) {

    for (int v = velocidade; v >= 0; v--) {
      escreverPWM(v);
      delay(20);
    }

    velocidade = 0;
    delay(200);
  }
}