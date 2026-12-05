import json

EXAMPLES = [
    {
        "instruction": (
            "MCU: ESP32 (dual-core, FreeRTOS). Hardware: N20 DC motors with quadrature encoders "
            "+ TB6612FNG driver, 100 Hz PID loop for wall centering. Symptom: Robot drives smoothly "
            "at low speed, but violently oscillates and jerks whenever the wall setpoint changes "
            "suddenly, even with low Kd."
        ),
        "output": """### 1. Root Cause Diagnosis
Two compounding firmware issues are destabilizing your control loop:
- **Derivative Kick:** Computing `Kd * (error - prev_error) / dt` differentiates the sudden step change in `setpoint`, causing a massive single-tick spike in motor PWM.
- **Unprotected Multi-Byte Encoder Reads:** If your ISR updates a 32-bit `volatile long encoder_count` while the 100 Hz PID task reads it without a critical section, core preemption can tear reads or drop counts during high-frequency bursts.

### 2. Register & Firmware Fixes (C++ / ESP-IDF)
1. **Switch to Derivative-on-Measurement:** Differentiate `-Kd * (measurement - prev_measurement) / dt` so setpoint steps do not trigger derivative spikes.
2. **Use ESP32 Hardware Pulse Counter (`PCNT`) or `portMUX` Critical Sections:** Offload quadrature decoding to the peripheral `PCNT` unit (zero CPU interrupt overhead) or guard reads with `taskENTER_CRITICAL`.

~~~cpp
portMUX_TYPE mux = portMUX_INITIALIZER_UNLOCKED;

float computePID(float setpoint, float meas, float dt) {
    float error = setpoint - meas;
    integral = constrain(integral + error * dt, -INTEGRAL_MAX, INTEGRAL_MAX);
    float derivative = -(meas - prev_meas) / dt; // immune to setpoint step
    prev_meas = meas;
    return Kp * error + Ki * integral + Kd * derivative;
}
~~~

### 3. Tuning Procedure
1. Set `Ki = 0, Kd = 0`; increase `Kp` until steady-state oscillation occurs around the centerline.
2. Add `Kd` (on measurement) to damp overshoot until step response settles within 1–2 cycles.
3. Add small `Ki` only to eliminate steady-state motor deadband asymmetry."""
    },
    {
        "instruction": (
            "MCU: STM32F411 (100 MHz). Hardware: TCRT5000 analog IR reflectance array connected "
            "to ADC1 (DMA circular mode) + 20 kHz motor PWM on TIM1. Symptom: ADC readings jump "
            "by +-180 counts whenever motor duty cycle crosses 40%, even when the robot is stationary."
        ),
        "output": """### 1. Root Cause Diagnosis
Two hardware/peripheral coupling mechanisms are injecting switching noise into your analog conversions:
- **Ground Bounce & Shared Return Path:** High `di/dt` motor PWM currents returning through the same ground trace as the IR sensors shift the analog ground reference (`VSSA`) relative to the MCU.
- **Short ADC Sample-and-Hold Window (`SMPx`):** High-impedance phototransistor voltage dividers (typically 10 kOhm+) cannot fully charge the ADC's internal sampling capacitor (`C_ADC`) within the default 3-cycle sample window, leaving residual switching transients on the cap.

### 2. Register & Firmware Fixes (C++ / STM32 HAL)
1. **Extend Channel Sample Time in `ADC1->SMPR2`:** Increase sample time from 3 cycles to `ADC_SAMPLETIME_84CYCLES` (or `144CYCLES`) so the input RC network settles completely.
2. **Trigger ADC1 Synchronously via `TIM1_TRGO`:** Configure `TIM1` Update Event (`MMS = 010` in `TIM1->CR2`) to trigger `ADC1` at the center of the PWM period—away from MOSFET switching edges.

~~~cpp
// Increase sample time for ADC1 Channels 0-3 (bits [11:0] in SMPR2, 0b100 = 84 cycles)
ADC1->SMPR2 &= ~(0xFFFU);
ADC1->SMPR2 |= (4U << 0) | (4U << 3) | (4U << 6) | (4U << 9);

// Trigger ADC1 conversion on TIM1 Update Event (TRGO)
TIM1->CR2 &= ~TIM_CR2_MMS;
TIM1->CR2 |= TIM_CR2_MMS_1; // 010: Update event as TRGO
~~~

### 3. Verification Procedure
1. Separate motor driver `PGND` and MCU `AGND` into a single star-ground point at the battery negative terminal, and place a 100 nF ceramic capacitor close to each ADC input pin.
2. Log 500 DMA samples at 0% and 50% PWM duty cycle; peak-to-peak ADC jitter should drop below +-8 counts."""
    },
    {
        "instruction": (
            "MCU: ESP32-WROOM-32. Hardware: MPU6050 6-axis IMU on I2C (GPIO 21 SDA, GPIO 22 SCL, "
            "400 kHz Fast Mode, 4.7 kOhm pull-ups). Symptom: After a watchdog or brownout reset "
            "while the robot is moving, `i2c_master_cmd_begin` permanently returns `ESP_ERR_TIMEOUT` "
            "until power is physically disconnected."
        ),
        "output": """### 1. Root Cause Diagnosis
**I2C Slave Bus Lockup (SDA Held Low):** When the ESP32 resets mid-transaction, the MPU6050 state machine remains frozen mid-byte while outputting a `0` bit, holding `SDA` low. Because the ESP32 I2C peripheral sees `SDA == 0` on boot, it assumes another master owns the bus and refuses to generate a `START` condition.

### 2. Register & Firmware Fixes (C++ / ESP-IDF)
Before initializing the I2C hardware driver on boot, bit-bang **9 clock pulses on `SCL`** while monitoring `SDA` in open-drain GPIO mode so the MPU6050 finishes shifting out its byte and releases `SDA`, then manually issue a `STOP` condition.

~~~cpp
void recoverI2CBus(gpio_num_t sda, gpio_num_t scl) {
    gpio_set_direction(sda, GPIO_MODE_INPUT_OUTPUT_OD);
    gpio_set_direction(scl, GPIO_MODE_INPUT_OUTPUT_OD);
    gpio_set_level(sda, 1);
    gpio_set_level(scl, 1);
    esp_rom_delay_us(10);

    // Clock SCL up to 9 times until slave releases SDA
    for (int i = 0; i < 9 && gpio_get_level(sda) == 0; i++) {
        gpio_set_level(scl, 0);
        esp_rom_delay_us(5);
        gpio_set_level(scl, 1);
        esp_rom_delay_us(5);
    }
    // Generate manual STOP condition (SDA low -> high while SCL is high)
    gpio_set_level(sda, 0);
    esp_rom_delay_us(5);
    gpio_set_level(sda, 1);
    esp_rom_delay_us(5);
}
~~~

### 3. Verification Procedure
1. Call `recoverI2CBus(GPIO_NUM_21, GPIO_NUM_22)` immediately before `i2c_param_config()` and `i2c_driver_install()`.
2. Trigger repeated `esp_restart()` calls during continuous IMU burst reads; verify `WHO_AM_I` (`0x68`) reads cleanly on every boot without a power cycle."""
    },
    {
        "instruction": (
            "MCU: ATmega328P (Arduino Nano, 16 MHz). Hardware: 2x DC motors driven via PWM on "
            "D9 and D10 + 1x SG90 gripper servo using `<Servo.h>` + HC-SR04 ultrasonic sensor using "
            "`pulseIn()`. Symptom: As soon as `servo.attach(6)` runs, one motor stops completely "
            "and the main loop freezes for ~30 ms whenever no obstacle is in front."
        ),
        "output": """### 1. Root Cause Diagnosis
Two hardware timer and blocking-I/O conflicts are breaking real-time execution:
- **Timer1 Hardware Resource Collision:** On the ATmega328P, `Servo.h` takes exclusive control of 16-bit `Timer1` (`TCCR1A`/`TCCR1B`), disabling hardware PWM outputs `OC1A` (Pin D9) and `OC1B` (Pin D10).
- **Blocking `pulseIn()` Stall:** Without a timeout argument, `pulseIn()` blocks the CPU for up to 1 second (or ~30 ms at 5 m range) waiting for the ultrasonic echo pulse, starving your motor control loop.

### 2. Register & Firmware Fixes (C++ / AVR)
1. **Relocate Motor PWM to `Timer2` (`OC2A` on D11, `OC2B` on D3):** Leaves `Timer1` dedicated to `Servo.h` without pin conflicts.
2. **Replace `pulseIn()` with Pin-Change Interrupts (`PCINT`) + `micros()`:** Measure echo pulse width asynchronously with zero loop blocking.

~~~cpp
volatile uint32_t echo_start = 0, echo_us = 0;

ISR(PCINT2_vect) { // Assuming ECHO is on Port D (e.g., D2)
    if (PIND & (1 << PD2)) echo_start = micros();
    else echo_us = micros() - echo_start;
}

void setupTimer2PWM() {
    pinMode(3, OUTPUT);
    pinMode(11, OUTPUT);
    // Fast PWM mode on Timer2, non-inverting on OC2A & OC2B, prescaler = 8 (~7.8 kHz)
    TCCR2A = (1 << COM2A1) | (1 << COM2B1) | (1 << WGM21) | (1 << WGM20);
    TCCR2B = (1 << CS21);
}
~~~

### 3. Verification Procedure
1. Move motor driver PWM inputs from D9/D10 to D11/D3 and write duty cycles directly to `OCR2A` and `OCR2B`.
2. Measure main loop execution time with `micros()`; verify total loop period remains deterministic below 2 ms even when the ultrasonic sensor faces open air."""
    },
    {
        "instruction": (
            "MCU: ESP32-S3. Hardware: 2S 7.4V LiPo -> AMS1117-3.3 LDO -> ESP32 + 2x N20 motors "
            "on DRV8833 + BLE telemetry streaming at 50 Hz. Symptom: Robot runs fine tethered to "
            "USB, but on battery it randomly reboots with `Brownout detector was triggered` whenever "
            "it reverses direction quickly while BLE is connected."
        ),
        "output": """### 1. Root Cause Diagnosis
**Simultaneous Inrush + RF Peak Current Sag:** Reversing a spinning DC motor draws nearly twice its stall current (`I = 2 * V / R_armature`), while BLE 2.4 GHz packet transmission adds ~250 mA current spikes. Combined with the AMS1117's high ~1.1 V dropout voltage and high trace inductance, the 3.3 V rail dips momentarily below the ESP32-S3's internal brownout threshold (~2.44 V in `RTC_CNTL_BROWN_OUT_REG`).

### 2. Register & Firmware Fixes (C++ / ESP-IDF)
1. **Add PWM Slew-Rate Limiting (Soft Direction Reversal):** Ramp motor duty cycle through zero over 40–60 ms instead of commanding an instantaneous `+100%` to `-100%` step.
2. **Replace Linear LDO & Add Bulk Decoupling:** Swap the AMS1117 for a low-dropout switching buck converter (e.g., MP1584 / TPS62130) and place a 470 uF low-ESR electrolytic + 100 nF ceramic capacitor directly across the DRV8833 `VM` pins.

~~~cpp
float applySlewLimit(float target_pwm, float current_pwm, float max_delta_per_tick) {
    float diff = target_pwm - current_pwm;
    if (diff > max_delta_per_tick) return current_pwm + max_delta_per_tick;
    if (diff < -max_delta_per_tick) return current_pwm - max_delta_per_tick;
    return target_pwm;
}
~~~

### 3. Verification Procedure
1. Probe the ESP32 3.3 V pin with an oscilloscope in AC-coupled single-shot trigger mode (falling edge at 3.0 V) during full-speed forward-to-reverse transitions.
2. Tune `max_delta_per_tick` until rail droop stays under 150 mV and `esp_reset_reason()` reports `ESP_RST_POWERON` across 50 consecutive reversals."""
    },
    {
        "instruction": (
            "MCU: STM32F401. Hardware: ICM-20948 9-axis IMU connected via SPI1 (4 MHz). "
            "Symptom: Reading `WHO_AM_I` (`0x00`) intermittently returns `0xFF` or `0x00` instead "
            "of `0xEA`, and gyro registers occasionally bit-shift by 1 bit."
        ),
        "output": """### 1. Root Cause Diagnosis
Two SPI protocol configuration mismatches are corrupting frames:
- **Clock Polarity/Phase (`CPOL`/`CPHA`) Mismatch:** The ICM-20948 requires **SPI Mode 3** (`CPOL = 1, CPHA = 1`—clock idles high, data sampled on rising edge). Running in Mode 0 (`CPOL = 0, CPHA = 0`) causes setup/hold violations that shift bits by 1 position.
- **Floating or Hardware-Pulsed `CS` Line:** Hardware `NSS` mode on STM32 pulses `CS` between bytes if the TX FIFO briefly empties, aborting multi-byte register reads mid-transaction, and leaving `CS` floating on boot puts the ICM-20948 into I2C mode.

### 2. Register & Firmware Fixes (C++ / STM32 HAL)
1. **Configure SPI1 for Mode 3 (`CPOL=1, CPHA=1`) and Software Slave Management (`SSM=1, SSI=1`):** Control `CS` explicitly via GPIO so it stays low across the entire address + data frame.
2. **Set Read Bit (`0x80`) and Disable I2C Interface (`USER_CTRL`):** OR `0x80` onto the register address for reads and set `I2C_IF_DIS` (`0x10`) in `USER_CTRL` (`0x03`) immediately after boot.

~~~cpp
// Configure SPI1 CR1: Master (MSTR), Mode 3 (CPOL=1, CPHA=1), Software NSS (SSM=1, SSI=1)
SPI1->CR1 &= ~(SPI_CR1_SPE);
SPI1->CR1 |= SPI_CR1_MSTR | SPI_CR1_CPOL | SPI_CR1_CPHA | SPI_CR1_SSM | SPI_CR1_SSI;
SPI1->CR1 |= SPI_CR1_SPE;

uint8_t readIMUReg(uint8_t reg) {
    uint8_t tx[2] = { static_cast<uint8_t>(reg | 0x80), 0x00 };
    uint8_t rx[2] = { 0, 0 };
    HAL_GPIO_WritePin(IMU_CS_GPIO_Port, IMU_CS_Pin, GPIO_PIN_RESET);
    HAL_SPI_TransmitReceive(&hspi1, tx, rx, 2, 10);
    HAL_GPIO_WritePin(IMU_CS_GPIO_Port, IMU_CS_Pin, GPIO_PIN_SET);
    return rx[1];
}
~~~

### 3. Verification Procedure
1. Add a 10 kOhm external pull-up resistor on `IMU_CS` so the pin never floats low during MCU reset.
2. Read `WHO_AM_I` 1,000 times in a tight loop; confirm 100% of reads return `0xEA` with zero bit-shifts."""
    },
    {
        "instruction": (
            "Hardware: 5-channel TCRT5000 IR line-follower array on a maze robot running in a "
            "hall with bright overhead sunlight and fluorescent lights. Symptom: Thresholds "
            "calibrated in the morning completely fail in the afternoon—all 5 sensors saturate "
            "near max ADC counts regardless of whether they are over white tiles or black tape."
        ),
        "output": """### 1. Root Cause Diagnosis
**DC Ambient IR Phototransistor Saturation:** Continuous-wave (always-on) IR emitters add their reflected signal on top of ambient sunlight and 100/120 Hz fluorescent flicker. When ambient IR current through the phototransistor (`I_C`) approaches `VCC / R_pullup`, the collector voltage saturates near ground (or `VCC`), leaving zero dynamic range to distinguish black tape from white surface reflectance.

### 2. Register & Firmware Fixes (C++ / Synchronous Modulation)
Drive all 5 IR emitter LEDs from a single GPIO/MOSFET switch (`IR_EN`) and perform **correlated double sampling** (`ADC_lit - ADC_ambient`) on every sensor sweep:
1. Read all 5 ADC channels with `IR_EN = LOW` (measures pure ambient light).
2. Switch `IR_EN = HIGH`, wait 50 us for phototransistor rise time, and read all 5 ADC channels again.
3. Subtract `ADC_ambient` from `ADC_lit` to cancel ambient light and 100 Hz flicker, and reduce the collector pull-up resistor from 10 kOhm to **3.3 kOhm** to prevent saturation in bright rooms.

~~~cpp
void readModulatedIR(uint16_t net_ir[5]) {
    uint16_t dark[5], lit[5];
    digitalWrite(IR_EN_PIN, LOW);
    delayMicroseconds(50);
    readADCArray(dark);

    digitalWrite(IR_EN_PIN, HIGH);
    delayMicroseconds(50);
    readADCArray(lit);
    digitalWrite(IR_EN_PIN, LOW); // saves ~80 mA average battery current

    for (int i = 0; i < 5; i++) {
        net_ir[i] = (lit[i] > dark[i]) ? (lit[i] - dark[i]) : 0;
    }
}
~~~

### 3. Verification Procedure
1. Shine a bright phone flashlight or desk lamp directly across the sensor bar and print `net_ir[0..4]` over serial.
2. Confirm `net_ir` stays stable within +-15 counts between dark and bright lighting while maintaining over 600 counts contrast between white tile and black tape."""
    },
]

with open("robotics_debug.jsonl", "w", encoding="utf-8") as f:
    for row in EXAMPLES:
        cleaned = {k: v.replace("~~~", "`" * 3) for k, v in row.items()}
        f.write(json.dumps(cleaned, ensure_ascii=False) + "\n")

print(f"Wrote {len(EXAMPLES)} valid JSONL records to robotics_debug.jsonl")