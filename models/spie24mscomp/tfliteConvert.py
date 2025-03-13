import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np

class args:
    batch_size = int(128)

train, datainfo = tfds.load("clic2021", with_info=True, batch_size=args.batch_size, shuffle_files=True)
dataset = train["train"].map(lambda i: tf.cast(tf.image.resize(i['image'], [320,320]), dtype=np.float32)).take(10)
dataset_np = np.asarray(list(map(lambda x: x[0], tfds.as_numpy(dataset))))

def representative_data_gen():
  for input_value in tf.data.Dataset.from_tensor_slices(dataset_np).batch(1).take(100):
    yield [input_value]


MODEL_NAME = 'analy-TEST-EnergyEff-UnboundMSEr1lmbda0.8alpha0.8-202503121914'
INPUT_MODEL_FILE = f'analysis/{MODEL_NAME}'
OUTPUT_UINT8IN_MODEL_FILE = f'tflites/tflUINT8IN{MODEL_NAME}.tflite'
OUTPUT_UINT8FULL_MODEL_FILE = f'tflites/tflUINT8FULL{MODEL_NAME}.tflite'

converter = tf.lite.TFLiteConverter.from_saved_model(INPUT_MODEL_FILE)

# https://stackoverflow.com/questions/62446514/how-to-generate-uint8-tflite-model-with-uint8-input-output
# https://ai.google.dev/edge/litert/models/post_training_integer_quant
converter.optimizations = [tf.lite.Optimize.OPTIMIZE_FOR_LATENCY]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.uint8
converter.inference_output_type = tf.float32
model_uint8in_quant = converter.convert()
with open(OUTPUT_UINT8IN_MODEL_FILE, 'wb') as f:
    f.write(model_uint8in_quant)
converter.inference_output_type = tf.uint8
model_uint8full_quant = converter.convert()
with open(OUTPUT_UINT8FULL_MODEL_FILE, 'wb') as f:
    f.write(model_uint8full_quant)


# edgetpu_compiler -sd -a -o edgetpu <tflite-model>