/*
  OV767X + TinyML ASL Sign Language Inference (Arduino Nano 33 BLE)
  Captures 160x120 (QQVGA) GRAYSCALE frames from OV7670, downsamples
  to 48x48 INT8, and runs inference with TensorFlow Lite for Microcontrollers.
*/

#include <Arduino_OV767X.h>
#include <math.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Copy quantized_tensor12_model_data.h into the same folder as this .ino
#include "FinalModel.h"

constexpr int CAM_WIDTH = 160;
constexpr int CAM_HEIGHT = 120;
constexpr int MODEL_WIDTH = 32;
constexpr int MODEL_HEIGHT = 32;
constexpr int NUM_CLASSES = 6;

const char* TARGET_CLASSES[NUM_CLASSES] = {"A", "B", "I", "O", "U", "V"};

// QQVGA (160x120) GRAYSCALE = 1 byte per pixel = 19,200 bytes
byte data[CAM_WIDTH * CAM_HEIGHT];

// 24 KB is plenty for Model 12 (6 KB peak activation SRAM)
constexpr int kTensorArenaSize = 24 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

tflite::AllOpsResolver resolver;
const tflite::Model* tfl_model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* model_input = nullptr;
TfLiteTensor* model_output = nullptr;

void downsample_and_quantize(const byte* src, int8_t* dst, float scale, int zero_point) {
  for (int y = 0; y < MODEL_HEIGHT; y++) {
    int src_y = (y * CAM_HEIGHT) / MODEL_HEIGHT;
    if (src_y >= CAM_HEIGHT) src_y = CAM_HEIGHT - 1;

    for (int x = 0; x < MODEL_WIDTH; x++) {
      int src_x = (x * CAM_WIDTH) / MODEL_WIDTH;
      if (src_x >= CAM_WIDTH) src_x = CAM_WIDTH - 1;

      uint8_t gray_u8 = src[src_y * CAM_WIDTH + src_x];
      float norm_val = static_cast<float>(gray_u8) / 255.0f;
      int q_val = static_cast<int>(roundf(norm_val / scale + static_cast<float>(zero_point)));

      if (q_val < -128) q_val = -128;
      if (q_val > 127) q_val = 127;

      dst[y * MODEL_WIDTH + x] = static_cast<int8_t>(q_val);
    }
  }
}

void setup() {
  Serial.begin(115200);
  while (!Serial);

  if (!Camera.begin(QQVGA, GRAYSCALE, 5)) {
    Serial.println("Failed to initialize camera!");
    while (1);
  }

  tfl_model = tflite::GetModel(model_data);
  if (tfl_model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema version mismatch!");
    while (1);
  }

  static tflite::MicroInterpreter static_interpreter(
      tfl_model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors() failed!");
    while (1);
  }

  model_input = interpreter->input(0);
  model_output = interpreter->output(0);

  Serial.println("Camera and TinyML model initialized.");
}

void loop() {
  Camera.readFrame(data);

  downsample_and_quantize(
      data, model_input->data.int8,
      model_input->params.scale, model_input->params.zero_point);

  unsigned long t_start = millis();
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("Inference failed!");
    return;
  }
  unsigned long latency_ms = millis() - t_start;

  int best_idx = 0;
  int8_t best_score = model_output->data.int8[0];
  for (int i = 1; i < NUM_CLASSES; i++) {
    int8_t score = model_output->data.int8[i];
    if (score > best_score) {
      best_score = score;
      best_idx = i;
    }
  }

  Serial.print("Detected Sign: ");
  Serial.print(TARGET_CLASSES[best_idx]);
  Serial.print(" | raw score: ");
  Serial.print(static_cast<int>(best_score));
  Serial.print(" | latency: ");
  Serial.print(latency_ms);
  Serial.println(" ms");

  delay(200);
}