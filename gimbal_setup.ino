/*
 * Two-Axis 3D Terrestrial LiDAR Scanner Firmware (ESP32) — Ready to Run
 * Hardware : ESP32 + 2x MG90S Metal-Gear Servos (Isolated 6V 4xAA, Shared GND)
 *            + PONO TSD10 Time-of-Flight LiDAR (UART2, 460800 baud, ESP32 5V pin)
 * Output   : CSV over USB Serial (115200 baud) -> "PanDeg,PolarTiltDeg,DistCm"
 *            Framed by "SCAN_START" and "SCAN_COMPLETE" for Python/Open3D.
 */

#include <ESP32Servo.h>
#include <math.h>

Servo panServo;
Servo tiltServo;

// ============================================================================
// 1. HARDWARE PIN MAPPING
// ============================================================================
const int PAN_PIN      = 18; // Bottom azimuth (horizontal) MG90S signal
const int TILT_PIN     = 19; // Top elevation (vertical) MG90S signal
const int LIDAR_RX_PIN = 16; // ESP32 RX2 -> TSD10 'T' (TX)
const int LIDAR_TX_PIN = 17; // ESP32 TX2 -> TSD10 'R' (RX)

// ============================================================================
// 2. SAFE EMPIRICAL MG90S CALIBRATION (CENTERED AT YOUR QUIET 1480 US)
//    Based on ~10.56 us/deg across typical 500-2400 us MG90S travel
// ============================================================================
const int NEUTRAL_US    = 1480;  // Quiet neutral park position
const int PAN_START_US  = 780;   // Safe left limit  (180 us buffer above 500 us)
const int PAN_END_US    = 2280;  // Safe right limit (120 us buffer below 2400 us)
const int TILT_LEVEL_US = 1000;  // Dead-level forward -> PolarTilt = 90 deg
const int TILT_UP_US    = 1960;  // Straight up (+90 deg) -> PolarTilt = 0 deg
                                 // (Swap 1000/1960 if your cloud renders upside-down)

// True physical angles matched to the pulse spans above (keeps walls flat)
const float ACTUAL_PAN_SPAN_DEG  = 142.0f; // 1600 us / 10.56 us per deg
const float ACTUAL_TILT_SPAN_DEG = 90.0f;  //  960 us / 10.56 us per deg

// ============================================================================
// 3. PONO TSD10 PROTOCOL & EXTENDED BIG-ROOM RANGE
// ============================================================================
const uint32_t TSD10_BAUD   = 460800; // Sensor UART baud rate
const uint8_t  TSD10_HEADER = 0x5C;   // 4-byte binary frame start byte
const int16_t  OFFSET_MM    = 7;      // +0.7 cm optical zero-plane offset
const uint16_t MIN_VALID_MM = 50;     // 5 cm hardware blind-zone cutoff
const uint16_t MAX_VALID_MM = 10000;  // Full 10 m TSD10 range for big-room test
                                      // (Set to 2000-2500 for miniature box later)

// ============================================================================
// 4. MOTION CONTROL, ANTI-STICTION & SCAN RESOLUTION
// ============================================================================
const int PWM_FRAME_MS        = 20;  // Standard 50 Hz servo refresh period
const int PAN_KICK_US         = 12;  // Gentle 1-frame impulse to defeat Pan stiction
const int PAN_KICK_MS         = 22;  // Holds kick for ~1 PWM frame
const int COLUMN_SETTLE_MS    = 150; // Mechanical damping pause before vertical sweep

const int TILT_STEP_PERIOD_MS = 50;  // Fixed 2x PWM kinetic cadence
const int TILT_DISCARD_MS     = 25;  // Discard stale frames during step travel
const int RETURN_GLIDE_STEP   = 20;  // Paced downward return (avoids gravity chatter)
const int RETURN_FRAME_MS     = 25;  // Downward glide frame interval

// Density Presets (with 1600 us Pan x 960 us Tilt span):
//   Fast Room Test : 25 / 24 -> ~2,665 pts (~2.5 min)
//   Balanced Room  : 20 / 20 -> ~3,969 pts (~3.8 min) [Default]
//   High-Res Mini  : 10 / 10 -> ~15,617 pts (~14.5 min)
const int PAN_COLUMN_STEP_US  = 22;
const int TILT_SAMPLE_STEP_US = 22;

// ============================================================================
// 5. RUNTIME STATE & NON-BLOCKING UART PARSER
// ============================================================================
const int PAN_MIN_LIMIT = (PAN_START_US < PAN_END_US) ? PAN_START_US : PAN_END_US;
const int PAN_MAX_LIMIT = (PAN_START_US > PAN_END_US) ? PAN_START_US : PAN_END_US;

int currentPanUs  = NEUTRAL_US;
int currentTiltUs = NEUTRAL_US;

uint8_t rxFrame[4];
uint8_t rxIdx        = 0;
bool    frameReady   = false;
bool    frameValid   = false;
float   latestDistCm = 0.0f;

float cleanZero(float value) {
  return (fabsf(value) < 0.005f) ? 0.0f : value;
}

// Maps Pan pulse width linearly to [0, ACTUAL_PAN_SPAN_DEG]
float panUsToDeg(int us) {
  if (PAN_END_US == PAN_START_US) return 0.0f;
  float t = (float)(us - PAN_START_US) / (float)(PAN_END_US - PAN_START_US);
  return cleanZero(constrain(t, 0.0f, 1.0f) * ACTUAL_PAN_SPAN_DEG);
}

// Maps Tilt pulse width to polar angle (Level = 90 deg, Straight Up = 0 deg)
float tiltUsToPolarDeg(int us) {
  if (TILT_UP_US == TILT_LEVEL_US) return 90.0f;
  float t = (float)(us - TILT_LEVEL_US) / (float)(TILT_UP_US - TILT_LEVEL_US);
  float elevationDeg = constrain(t, 0.0f, 1.0f) * ACTUAL_TILT_SPAN_DEG;
  return cleanZero(90.0f - elevationDeg);
}

// Continuously parses 4-byte TSD10 frames: [0x5C, Dist_L, Dist_H, ~(Dist_L + Dist_H)]
void pollLidar() {
  while (Serial2.available() > 0) {
    uint8_t b = Serial2.read();
    if (rxIdx == 0 && b != TSD10_HEADER) continue;

    rxFrame[rxIdx++] = b;

    if (rxIdx == 4) {
      uint8_t distL       = rxFrame[1];
      uint8_t distH       = rxFrame[2];
      uint8_t expectedChk = (uint8_t)(~(uint8_t)(distL + distH));

      if (rxFrame[3] == expectedChk) {
        uint16_t rawMm = (uint16_t)distL | ((uint16_t)distH << 8);

        if (rawMm != 65535 && rawMm >= MIN_VALID_MM && rawMm <= MAX_VALID_MM) {
          latestDistCm = cleanZero((rawMm + OFFSET_MM) / 10.0f);
          frameValid   = true;
        } else {
          frameValid   = false;
        }
        frameReady = true;
        rxIdx = 0;
      } else {
        // Resynchronize on next 0x5C header inside buffered bytes
        int nextHeader = -1;
        for (int i = 1; i < 4; i++) {
          if (rxFrame[i] == TSD10_HEADER) {
            nextHeader = i;
            break;
          }
        }
        if (nextHeader != -1) {
          int remaining = 4 - nextHeader;
          for (int i = 0; i < remaining; i++) {
            rxFrame[i] = rxFrame[nextHeader + i];
          }
          rxIdx = remaining;
        } else {
          rxIdx = 0;
        }
      }
    }
  }
}

void waitPolling(unsigned long durationMs) {
  unsigned long t0 = millis();
  while ((millis() - t0) < durationMs) {
    pollLidar();
  }
}

void smoothGlide(Servo &servo, int &currentUs, int targetUs, int stepUs, int frameMs = PWM_FRAME_MS) {
  if (currentUs == targetUs) return;
  int dir = (targetUs > currentUs) ? 1 : -1;

  while (currentUs != targetUs) {
    int nextUs = currentUs + (dir * stepUs);
    if ((dir > 0 && nextUs > targetUs) || (dir < 0 && nextUs < targetUs)) {
      nextUs = targetUs;
    }
    currentUs = nextUs;
    servo.writeMicroseconds(currentUs);
    waitPolling(frameMs);
  }
}

void movePanColumn(int targetUs) {
  if (targetUs == currentPanUs) return;

  if (PAN_KICK_US > 0) {
    int dir = (targetUs > currentPanUs) ? 1 : -1;
    int kickUs = constrain(targetUs + (dir * PAN_KICK_US), PAN_MIN_LIMIT, PAN_MAX_LIMIT);
    panServo.writeMicroseconds(kickUs);
    waitPolling(PAN_KICK_MS);
  }

  panServo.writeMicroseconds(targetUs);
  currentPanUs = targetUs;
  waitPolling(COLUMN_SETTLE_MS);
}

void stepTiltAndSample(int targetTiltUs) {
  unsigned long stepStart = millis();

  if (targetTiltUs != currentTiltUs) {
    currentTiltUs = targetTiltUs;
    tiltServo.writeMicroseconds(currentTiltUs);
  }

  // Phase A (0 - 16 ms): Allow shaft travel and discard stale UART frames
  while ((millis() - stepStart) < TILT_DISCARD_MS) {
    pollLidar();
  }

  // Phase B (16 - 40 ms): Capture a fresh 50 Hz TSD10 frame (20 ms period)
  frameReady = false;
  frameValid = false;
  while ((millis() - stepStart) < TILT_STEP_PERIOD_MS) {
    pollLidar();
  }

  if (!frameReady || !frameValid) return;

  Serial.print(panUsToDeg(currentPanUs), 2);
  Serial.print(",");
  Serial.print(tiltUsToPolarDeg(currentTiltUs), 2);
  Serial.print(",");
  Serial.println(latestDistCm, 2);
}

// ============================================================================
// 6. INITIALIZATION & MAIN SCAN ROUTINE
// ============================================================================
void setup() {
  Serial.begin(115200);
  Serial2.begin(TSD10_BAUD, SERIAL_8N1, LIDAR_RX_PIN, LIDAR_TX_PIN);
  delay(1000); // Gives Python time to open the serial port after reset

  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);

  panServo.setPeriodHertz(50);
  tiltServo.setPeriodHertz(50);

  // Pre-load neutral 1480 us before attaching to prevent startup snap
  panServo.writeMicroseconds(currentPanUs);
  panServo.attach(PAN_PIN, 500, 2500);
  waitPolling(350);

  tiltServo.writeMicroseconds(currentTiltUs);
  tiltServo.attach(TILT_PIN, 500, 2500);
  waitPolling(350);

  smoothGlide(tiltServo, currentTiltUs, TILT_LEVEL_US, 15, RETURN_FRAME_MS);
  waitPolling(200);
  smoothGlide(panServo, currentPanUs, PAN_START_US, 15, PWM_FRAME_MS);
  waitPolling(300);

  Serial.println("SCAN_START");
}

void loop() {
  int panDir   = (PAN_END_US >= PAN_START_US) ? 1 : -1;
  int panSpan  = abs(PAN_END_US - PAN_START_US);
  int tiltDir  = (TILT_UP_US >= TILT_LEVEL_US) ? 1 : -1;
  int tiltSpan = abs(TILT_UP_US - TILT_LEVEL_US);

  // Outer loop: Horizontal Pan sweep (Left -> Right)
  for (int pOff = 0; pOff <= panSpan; pOff += PAN_COLUMN_STEP_US) {
    int targetPanUs = PAN_START_US + (panDir * pOff);
    movePanColumn(targetPanUs);

    // Inner loop: Vertical Tilt sweep (Level -> Straight Up, eliminates backlash)
    for (int tOff = 0; tOff <= tiltSpan; tOff += TILT_SAMPLE_STEP_US) {
      int targetTiltUs = TILT_LEVEL_US + (tiltDir * tOff);
      stepTiltAndSample(targetTiltUs);
    }

    // Smooth non-sampling downward return before advancing Pan
    smoothGlide(tiltServo, currentTiltUs, TILT_LEVEL_US, RETURN_GLIDE_STEP, RETURN_FRAME_MS);
    waitPolling(100);
  }

  Serial.println("SCAN_COMPLETE");

  // Park quietly at 1480 us and detach PWM so motors stay silent and save AA cells
  smoothGlide(panServo, currentPanUs, NEUTRAL_US, 15, PWM_FRAME_MS);
  waitPolling(200);
  smoothGlide(tiltServo, currentTiltUs, NEUTRAL_US, 15, RETURN_FRAME_MS);
  waitPolling(200);

  panServo.detach();
  tiltServo.detach();

  while (true) {
    delay(1000); // Press ESP32 EN/RST button to start the next scan
  }
}