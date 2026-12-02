import os

# 1. Disable oneDNN floating-point notices
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# 2. Filter out TensorFlow C++ info logs (0 = all, 1 = filter INFO, 2 = filter INFO+WARNING, 3 = filter all)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import csv
import glob
import re
import time
from datetime import datetime
from PIL import Image
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt


#ORIGINAL MODEL
TARGET_CLASSES = ["A", "B", "I", "O", "U", "V"]
SAMPLES_PER_CLASS = 50
IMG_SIZE = (48, 48)

# Auto-matches CSV filename to the script name:
#   quantized_tensor.py  -> results.csv
#   quantized_tensor1.py -> result1.csv
#   quantized_tensor2.py -> result2.csv
SCRIPT_STEM = os.path.splitext(os.path.basename(__file__))[0]
_num_match = re.search(r'(\d+)$', SCRIPT_STEM)
RESULTS_CSV = f"result{_num_match.group(1)}.csv" if _num_match else "results.csv"
RUN_NAME = SCRIPT_STEM


def load_and_split_asl_dataset(test_r=0.25, batch_size=16):
    images, labels = [], []
    for class_idx, letter in enumerate(TARGET_CLASSES):
        folder = os.path.join("dataset_images", f"{letter}_samples")
        files = sorted(glob.glob(os.path.join(folder, "*.*")))[:SAMPLES_PER_CLASS]
        for f in files:
            with Image.open(f) as img:
                img = img.convert('L').resize(IMG_SIZE, Image.BILINEAR)
                arr = np.array(img, dtype=np.float32) / 255.0
                images.append(arr)
                labels.append(class_idx)

    # Convert to NumPy arrays; add channel dimension: (N, 48, 48, 1)
    X = np.expand_dims(np.array(images, dtype=np.float32), axis=-1)
    y = np.array(labels, dtype=np.int32)

    # Test and Train split, stratified to ensure near equal inclusion of classes in training and testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_r, stratify=y)

    train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(len(y_train)).batch(batch_size)
    test_dataset = tf.data.Dataset.from_tensor_slices((X_test, y_test)).batch(batch_size)
    return (X_train, y_train, train_dataset), (X_test, y_test, test_dataset)


# CNN Architecture, works for 48x48 image, using 3x3 filters
def build_tinyml_cnn(input_shape=(48, 48, 1), num_classes=6):
    model = tf.keras.Sequential([
        # Explicit input layer to clear Keras 3 warnings
        tf.keras.layers.Input(shape=input_shape),

        # Layer 1: Stride-2 immediately reduces 48x48 to 24x24, cutting activation SRAM footprint
        tf.keras.layers.Conv2D(16, (3, 3), strides=2, padding='same'),
        tf.keras.layers.ReLU(max_value=6.0),  # ReLU6 prevents INT8 overflow

        # Layer 2: Feature extraction
        tf.keras.layers.Conv2D(32, (3, 3), strides=1, padding='same'),
        tf.keras.layers.ReLU(max_value=6.0),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),  # Downsamples 24x24 -> 12x12

        # Layer 3: Consolidates spatial representation
        tf.keras.layers.Conv2D(32, (3, 3), strides=1, padding='same'),
        tf.keras.layers.ReLU(max_value=6.0),

        # Collapse spatial grid to a compact 2x2 quadrant layout without parameter explosion
        tf.keras.layers.AveragePooling2D(pool_size=(6, 6)),  # Downsamples 12x12 -> 2x2
        tf.keras.layers.Flatten(),                           # 2 * 2 * 32 = 128 inputs to dense layer

        # Classification Head: 6 classes (A, B, I, O, U, V)
        tf.keras.layers.Dense(num_classes)
    ])
    return model


# Diagnostic plotting helpers
def plot_training_history(history):
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    epochs = range(1, len(loss) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, loss, 'b-', label='Training Loss')
    ax1.plot(epochs, val_loss, 'r--', label='Validation Loss')
    ax1.set_title('Training vs Validation Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.grid(True)
    ax1.legend()

    ax2.plot(epochs, acc, 'b-', label='Training Accuracy')
    ax2.plot(epochs, val_acc, 'r--', label='Validation Accuracy')
    ax2.set_title('Training vs Validation Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.grid(True)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(f'{SCRIPT_STEM}_training_history.png', dpi=200)
    print("Saved training curves to 'training_history.png'.")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, filename, title='Test Split Confusion Matrix'):
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=TARGET_CLASSES,
           yticklabels=TARGET_CLASSES,
           title=title,
           ylabel='True Gesture',
           xlabel='Predicted Gesture')

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    print(f"Saved confusion matrix to '{filename}'.")
    plt.close()


# Measure unquantized FP32 TFLite FlatBuffer size for apples-to-apples comparison with INT8
def get_fp32_tflite_size_kb(model):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    fp32_tflite = converter.convert()
    return len(fp32_tflite) / 1024.0


# Estimate peak INT8 activation SRAM (largest input + output tensor pair across all layers)
def estimate_peak_int8_activation_kb(model):
    peak_bytes = 0
    prev_elements = int(np.prod(model.input_shape[1:]))
    for layer in model.layers:
        out_shape = layer.output.shape
        out_elements = int(np.prod([d for d in out_shape[1:] if d is not None]))
        # 1 byte per activation in INT8; both input and output buffers coexist during a layer op
        pair_bytes = prev_elements + out_elements
        if pair_bytes > peak_bytes:
            peak_bytes = pair_bytes
        prev_elements = out_elements
    return peak_bytes / 1024.0


# INT8 post-training quantization conversion helper
def quantize_model_to_tflite(model, X_train, output_path="asl_tinyml_model_quant_int8.tflite"):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    # Generator providing representative real image samples to calibrate INT8 scale and zero points
    def representative_dataset():
        for i in range(min(100, len(X_train))):
            yield [np.expand_dims(X_train[i], axis=0)]

    converter.representative_dataset = representative_dataset
    # Enforce pure full-integer quantization (inputs, weights, activations, outputs)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_quant_model = converter.convert()
    with open(output_path, "wb") as f:
        f.write(tflite_quant_model)

    int8_size_kb = len(tflite_quant_model) / 1024.0
    print(f"Saved INT8 quantized FlatBuffer to '{output_path}'.")
    print(f"Quantized Model Size: {int8_size_kb:.2f} KB")
    return output_path, int8_size_kb


# Verify INT8 TFLite FlatBuffer accuracy, latency, and extract Arduino quantization parameters
def evaluate_quantized_tflite(tflite_path, X_test, y_test):
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    # Extract scale and zero_point needed later for C++ camera input preprocessing
    in_scale, in_zero_point = input_details['quantization']
    out_scale, out_zero_point = output_details['quantization']

    print("\n" + "=" * 60)
    print("INT8 TFLITE MODEL VERIFICATION & ARDUINO PARAMETERS:")
    print(f"  Input Scale:       {in_scale:.6f}")
    print(f"  Input Zero-Point:  {in_zero_point}")
    print(f"  Output Scale:      {out_scale:.6f}")
    print(f"  Output Zero-Point: {out_zero_point}")

    correct = 0
    quant_preds = []
    latencies_ms = []

    for i in range(len(X_test)):
        # Quantize Float32 [0.0, 1.0] test image to INT8 [-128, 127] exactly as Arduino will
        img_float = np.expand_dims(X_test[i], axis=0)
        img_int8 = np.round(img_float / in_scale + in_zero_point).astype(np.int8)

        interpreter.set_tensor(input_details['index'], img_int8)

        start_t = time.perf_counter()
        interpreter.invoke()
        end_t = time.perf_counter()
        latencies_ms.append((end_t - start_t) * 1000.0)

        output_int8 = interpreter.get_tensor(output_details['index'])[0]
        pred_class = int(np.argmax(output_int8))
        quant_preds.append(pred_class)

        if pred_class == y_test[i]:
            correct += 1

    quant_acc = (correct / len(y_test)) * 100.0
    avg_latency = float(np.mean(latencies_ms))

    print("-" * 60)
    print(f"  INT8 Test Accuracy: {quant_acc:.2f}% ({correct}/{len(y_test)} correct)")
    print(f"  Avg PC Inference:   {avg_latency:.3f} ms / frame")
    print("=" * 60)

    # Save a separate confusion matrix specifically for the quantized INT8 model
    plot_confusion_matrix(
        y_test,
        np.array(quant_preds),
        filename=f'{SCRIPT_STEM}_confusion_matrix_int8.png',
        title='INT8 Quantized Test Confusion Matrix'
    )

    return quant_acc, avg_latency


# Append run metrics to CSV for side-by-side comparison across experiments
def log_run_to_csv(metrics, csv_path=RESULTS_CSV):
    file_exists = os.path.isfile(csv_path)
    fieldnames = list(metrics.keys())

    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(metrics)

    print(f"\nLogged run '{metrics['run_name']}' to '{csv_path}'.")


# C-Header byte dumper compatible with Arduino Nano 33 BLE (TensorFlow Lite for Microcontrollers)
def hex_to_c_header(tflite_path, header_path=f"{SCRIPT_STEM}_model_data.h", array_name="model_data"):
    with open(tflite_path, "rb") as f:
        bytes_data = f.read()

    header_content = []
    header_content.append(f"// Auto-generated Arduino C Header for TinyML ASL Gesture Recognition\n")
    header_content.append(f"#ifndef {array_name.upper()}_H\n")
    header_content.append(f"#define {array_name.upper()}_H\n\n")
    header_content.append(f"// 4-byte memory alignment attribute required by TFLite MicroInterpreter\n")
    header_content.append(f"const unsigned char {array_name}[] __attribute__((aligned(4))) = {{\n  ")

    hex_lines = []
    for i, byte in enumerate(bytes_data):
        hex_lines.append(f"0x{byte:02x}")
        if (i + 1) % 12 == 0 and (i + 1) < len(bytes_data):
            hex_lines.append(",\n  ")
        elif (i + 1) < len(bytes_data):
            hex_lines.append(", ")

    header_content.append("".join(hex_lines))
    header_content.append(f"\n}};\n\n")
    header_content.append(f"const int {array_name}_len = {len(bytes_data)};\n\n")
    header_content.append(f"#endif // {array_name.upper()}_H\n")

    with open(header_path, "w") as f:
        f.writelines(header_content)

    print(f"Saved C array header to '{header_path}'. Length: {len(bytes_data)} bytes.")


# Main training, evaluation, logging, and C export execution
if __name__ == "__main__":
    (X_tr, y_tr, train_ds), (X_te, y_te, test_ds) = load_and_split_asl_dataset()
    print("=" * 60)
    print(f"Dataset Split (75/25):")
    print(f"  Training Set: {X_tr.shape[0]} images | Tensor Shape: {X_tr.shape}")
    print(f"  Testing Set:   {X_te.shape[0]} images | Tensor Shape: {X_te.shape}")
    print("=" * 60)

    # 1. Build and Compile Model
    model = build_tinyml_cnn(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 1), num_classes=len(TARGET_CLASSES))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )

    # 2. Train Model
    epochs = 40
    batch_size = 16
    print(f"\nStarting Training ({epochs} Epochs, Batch Size {batch_size})...")
    history = model.fit(
        X_tr, y_tr,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_te, y_te),
        verbose=1
    )

    # 3. Evaluate Final Test Performance (FP32)
    test_loss, test_acc = model.evaluate(X_te, y_te, verbose=0)
    fp32_acc_pct = test_acc * 100.0
    print("\n" + "=" * 60)
    print(f"FINAL HELD-OUT TEST RESULTS:")
    print(f"  Test Loss:     {test_loss:.4f}")
    print(f"  Test Accuracy: {fp32_acc_pct:.2f}%")
    print("=" * 60)

    # 4. Save Model Weights (Keras Checkpoint)
    model.save(f"{SCRIPT_STEM}_model.keras")
    print("Saved trained weights to 'asl_tinyml_model.keras'.")

    # 5. Generate Diagnostic Plots
    plot_training_history(history)

    y_pred_logits = model.predict(X_te)
    y_pred = np.argmax(y_pred_logits, axis=1)
    plot_confusion_matrix(y_te, y_pred, filename=f"{SCRIPT_STEM}_confusion_matrix.png")

    # 6. Quantize to INT8 FlatBuffer and Export Arduino C Header
    print("\nStarting INT8 Post-Training Quantization...")
    fp32_tflite_kb = get_fp32_tflite_size_kb(model)
    tflite_file, int8_tflite_kb = quantize_model_to_tflite(model, X_tr, output_path=f"{SCRIPT_STEM}_quant_int8.tflite")
    int8_acc_pct, avg_latency_ms = evaluate_quantized_tflite(tflite_file, X_te, y_te)
    hex_to_c_header(tflite_file, header_path="model_data.h")

    # 7. Log All Run Metrics to CSV (auto-named from script filename)
    total_params = model.count_params()
    peak_sram_kb = estimate_peak_int8_activation_kb(model)
    run_metrics = {
        "run_name": RUN_NAME,
        "img_size": f"{IMG_SIZE[0]}x{IMG_SIZE[1]}",
        "channels": 1,
        "epochs": epochs,
        "batch_size": batch_size,
        "total_params": total_params,
        "fp32_test_loss": round(float(test_loss), 4),
        "fp32_test_acc_pct": round(fp32_acc_pct, 2),
        "int8_test_acc_pct": round(int8_acc_pct, 2),
        "acc_drop_pct": round(fp32_acc_pct - int8_acc_pct, 2),
        "fp32_tflite_kb": round(fp32_tflite_kb, 2),
        "int8_tflite_kb": round(int8_tflite_kb, 2),
        "size_reduction_x": round(fp32_tflite_kb / int8_tflite_kb, 2) if int8_tflite_kb > 0 else 0.0,
        "est_peak_sram_kb": round(peak_sram_kb, 2),
        "pc_int8_latency_ms": round(avg_latency_ms, 3),
    }
    log_run_to_csv(run_metrics)
# Main training and evaluation execution
#if __name__ == "__main__":
#    (X_tr, y_tr, train_ds), (X_te, y_te, test_ds) = load_and_split_asl_dataset()
#    print("=" * 60)
#    print(f"Dataset Split (75/25):")
#    print(f"  Training Set: {X_tr.shape[0]} images | Tensor Shape: {X_tr.shape}")
#    print(f"  Testing Set:   {X_te.shape[0]} images | Tensor Shape: {X_te.shape}")
#    print("=" * 60)
#    
#    # 1. Build and Compile Model
#    model = build_tinyml_cnn()
#    model.compile(
#        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
#        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
#        metrics=['accuracy']
#    )
#    
#    # 2. Train Model
#    print("\nStarting Training (40 Epochs, Batch Size 16)...")
#    history = model.fit(
#        X_tr, y_tr,
#        epochs=40,
#        batch_size=16,
#        validation_data=(X_te, y_te),
#        verbose=1
#    )
#    
#    # 3. Evaluate Final Test Performance
#    test_loss, test_acc = model.evaluate(X_te, y_te, verbose=0)
#    print("\n" + "=" * 60)
#    print(f"FINAL HELD-OUT TEST RESULTS:")
#    print(f"  Test Loss:     {test_loss:.4f}")
#    print(f"  Test Accuracy: {test_acc * 100:.2f}%")
#    print("=" * 60)
#
#    # 4. Save Model Weights
#    os.makedirs("models", exist_ok=True)
#    model.save("asl_tinyml_model.keras")
#    print("Saved trained weights to 'asl_tinyml_model.keras'.")
#
#    # 5. Generate Diagnostic Plots
#    plot_training_history(history)
#    
#    y_pred_logits = model.predict(X_te)
#    y_pred = np.argmax(y_pred_logits, axis=1)
#    plot_confusion_matrix(y_te, y_pred)

# Execution and memory footprint diagnostics
#if __name__ == "__main__":
#    (X_tr, y_tr, train_ds), (X_te, y_te, test_ds) = load_and_split_asl_dataset()
#    print("=" * 60)
#    print(f"Dataset Split (75/25):")
#    print(f"  Training Set: {X_tr.shape[0]} images | Tensor Shape: {X_tr.shape}")
#    print(f"  Testing Set:   {X_te.shape[0]} images | Tensor Shape: {X_te.shape}")
#    print("=" * 60)
#    
#    # Instantiate and inspect model
#    model = build_tinyml_cnn()
#    print("\nTinyML Model Architecture & Parameter Summary:")
#    model.summary()

# Size Testing for image arrays for model training and testing
#if __name__ == "__main__":
#    (X_tr, y_tr, train_ds), (X_te, y_te, test_ds) = load_and_split_asl_dataset()
#    print(f"TensorFlow Dataset Split (75/25):")
#    print(f"  X_train shape: {X_tr.shape} | y_train shape: {y_tr.shape}")
#    print(f"  X_test shape:  {X_te.shape}  | y_test shape:  {y_te.shape}")

# Quick verification test
#if __name__ == "__main__":
#    X, y, dataset = load_and_split_asl_dataset()
#    for batch_x, batch_y in dataset.take(1):
#        print(f"Loaded {len(y)} total samples.")
#        print(f"TensorFlow Batch Shape: {batch_x.shape} (Batch, H, W, Channels)")