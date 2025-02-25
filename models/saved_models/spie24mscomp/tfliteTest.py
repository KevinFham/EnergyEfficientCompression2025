from PIL import Image
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

ANALYSIS_MODEL = 'tfanalysis-EnergyEff-UnboundMSEr0e500lmbda0.8alpha0.8-202502182204.tflite'
ANALYSIS_MODEL_PATH = f'/home/kevin/Desktop/energyefficientcompression2025/models/saved_models/spie24mscomp/tflite_files/{ANALYSIS_MODEL}'
SYNTHESIS_MODEL = 'synthesis-EnergyEff-UnboundMSEr0e500lmbda0.8alpha0.8-202502182204'
SYNTHESIS_MODEL_PATH = f'/home/kevin/Desktop/energyefficientcompression2025/models/saved_models/spie24mscomp/{SYNTHESIS_MODEL}'
TEST_IMAGE_PATH = '/home/kevin/Research/DB/clic2021/1/1a01a830fafeea261656b5d79e28d509.png'

class args:
    learning_rate = 0.002
    weight_decay = 1e-6

# Perform Analysis
interpreter = tf.lite.Interpreter(model_path=ANALYSIS_MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
input_shape = input_details[0]['shape']
image = Image.open(TEST_IMAGE_PATH).convert('RGB')
image = image.resize((input_shape[1], input_shape[2]))
image_f32 = np.array([image], dtype=np.float32)

interpreter.set_tensor(input_details[0]['index'], image_f32)
interpreter.invoke()
latent = interpreter.get_tensor(output_details[0]['index'])[0]


# Perform Synthesis
model = tf.keras.models.load_model(SYNTHESIS_MODEL_PATH)
model.compile()
decompressed_image = model(tf.convert_to_tensor(np.array([latent])))
decompressed_image = np.uint8(decompressed_image[0])


# Plot
fig, axis = plt.subplots(2, 2)
axis[0, 0].imshow(image)
axis[0, 0].set_title("Original", fontsize=10, fontweight='bold')

axis[0, 1].imshow(latent)
axis[0, 1].set_title("Analysis", fontsize=10, fontweight='bold')

axis[1, 0].imshow(decompressed_image)
axis[1, 0].set_title("Synthesis", fontsize=10, fontweight='bold')

axis[1, 1].text(0, .5, s=f'Name: {ANALYSIS_MODEL}')
axis[1, 1].axis('off')
plt.show()
