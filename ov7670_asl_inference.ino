/*
  OV767X + TinyML ASL Sign Language Inference (Arduino Nano 33 BLE)
  Captures 160x120 (QQVGA) GRAYSCALE frames from OV7670, downsamples
  to 48x48 INT8, and runs inference with TensorFlow Lite for Microcontrollers.
*/

#include <Arduino_OV767X.h>
#include <math.h>
#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

// Update this filename to match your exported C header
#include "asl_tinyml_train_model_data.h"

// Replace these with the exact values printed by evaluate_quantized_tflite()
constexpr float INPUT_SCALE = 0.00392157f;
constexpr int INPUT_ZERO_POINT = -128;

constexpr int CAM_WIDTH = 160;
constexpr int CAM_HEIGHT = 120;
constexpr int MODEL_WIDTH = 48;
constexpr int MODEL_HEIGHT = 48;
constexpr int NUM_CLASSES = 6;

const char* TARGET_CLASSES[NUM_CLASSES] = {"A", "B", "I", "O", "U", "V"};

// QQVGA (160x120) GRAYSCALE = 1 byte per pixel = 19,200 bytes
byte data[CAM_WIDTH * CAM_HEIGHT];

// TFLite Micro arena and globals
constexpr int kTensorArenaSize = 49152; // 48 KB
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

tflite::MicroErrorReporter micro_error_reporter;
tflite::AllOpsResolver resolver;
const tflite::Model* tfl_model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* model_input = nullptr;
TfLiteTensor* model_output = nullptr;

void downsample_and_quantize_48x48(const byte* src, int8_t* dst) {
  for (int y = 0; y < MODEL_HEIGHT; y++) {
    int src_y = (y * CAM_HEIGHT) / MODEL_HEIGHT;
    if (src_y >= CAM_HEIGHT) src_y = CAM_HEIGHT - 1;

    for (int x = 0; x < MODEL_WIDTH; x++) {
      int src_x = (x * CAM_WIDTH) / MODEL_WIDTH;
      if (src_x >= CAM_WIDTH) src_x = CAM_WIDTH - 1;

      uint8_t gray_u8 = src[src_y * CAM_WIDTH + src_x];
      float norm_val = static_cast<float>(gray_u8) / 255.0f;
      int q_val = static_cast<int>(roundf(norm_val / INPUT_SCALE + static_cast<float>(INPUT_ZERO_POINT)));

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
      tfl_model, resolver, tensor_arena, kTensorArenaSize, &micro_error_reporter);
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

  downsample_and_quantize_48x48(data, model_input->data.int8);

  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("Inference failed!");
    return;
  }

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
  Serial.print(" (raw score: ");
  Serial.print(static_cast<int>(best_score));
  Serial.println(")");

  delay(200);
}