from PIL import Image
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

ANALYSIS_MODEL = 'tflUINT8INanaly-TEST-EnergyEff-UnboundMSEr1lmbda0.8alpha0.8-202503121914.tflite'
ANALYSIS_MODEL_PATH = f'/home/kevin/Desktop/spie24mscomp/tflites/{ANALYSIS_MODEL}'
SYNTHESIS_MODEL = 'synth-TEST-EnergyEff-UnboundMSEr1lmbda0.8alpha0.8-202503121914'
SYNTHESIS_MODEL_PATH = f'/home/kevin/Desktop/spie24mscomp/synthesis/{SYNTHESIS_MODEL}'
TEST_IMAGE_PATHS = [
    '/home/kevin/Research/DB/clic2021/1/1a01a830fafeea261656b5d79e28d509.png',
    '/home/kevin/Research/DB/clic2021/0/0a1d181869ace78e69ab9a93494fb6bf.png',
    '/home/kevin/Research/DB/clic2021/0/0a0f70218323ff36bcd034c1ec492ca5.png',
    '/home/kevin/Research/DB/clic2021/0/0a90848c6147e5cc1a48fb424e5cc90b.png',
    '/home/kevin/Research/DB/clic2021/0/0b4def1d173db7a74890b7f490fefe16.png',
    '/home/kevin/Research/DB/clic2021/0/0b4de1cead6c7d84f657de903af883a8.png',
    '/home/kevin/Research/DB/clic2021/0/0acda15f551d9bfc554b0b0055f9c8e5.png',
]

class args:
    learning_rate = 0.002
    weight_decay = 1e-6

# Perform Analysis
interpreter = tf.lite.Interpreter(model_path=ANALYSIS_MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
input_shape = input_details[0]['shape']

for image_path in TEST_IMAGE_PATHS:
    image = Image.open(image_path).convert('RGB')
    image = image.resize((input_shape[1], input_shape[2]))
    image_f32 = np.array([image], dtype=np.float32)

    # interpreter.set_tensor(input_details[0]['index'], image_f32)
    interpreter.set_tensor(input_details[0]['index'], np.array([image]))
    interpreter.invoke()
    latent = interpreter.get_tensor(output_details[0]['index'])[0]


    # Perform Synthesis
    model = tf.keras.models.load_model(SYNTHESIS_MODEL_PATH)
    model.compile()
    # synthesis = model.synthesis_transform
    # synthesis.compile(tf.keras.optimizers.AdamW(learning_rate=args.learning_rate, weight_decay=args.weight_decay))
    decompressed_image = model(tf.convert_to_tensor(np.array([latent])))
    decompressed_image = np.uint8(decompressed_image[0])


    # Plot
    fig, axis = plt.subplots(2, 2)
    fig.suptitle('Results')
    axis[0, 0].imshow(image)
    axis[0, 0].set_title("Original (320x320x3)", fontsize=10, fontweight='bold')
    axis[0, 0].axis('off')

    axis[0, 1].imshow(latent)
    axis[0, 1].set_title("Analysis (40x40x3)", fontsize=10, fontweight='bold')
    axis[0, 1].axis('off')

    axis[1, 0].imshow(decompressed_image)
    axis[1, 0].set_title("Synthesis (320x320x3)", fontsize=10, fontweight='bold')
    axis[1, 0].axis('off')

    axis[1, 1].text(0, .5, s=f'PSNR: {-1}')
    axis[1, 1].axis('off')
    plt.show()