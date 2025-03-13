import numpy as np
import matplotlib.pyplot as plt
# import oscar2024Scale as os2024MS
# import oscar2024ScaleMSCompTINY as os2024Scale
import oscar2024ScaleEdgeComp as os2024EdgeComp
import tensorflow as tf
from tensorflow.errors import InvalidArgumentError
import keras

import tensorflow_compression as tfc

import wandb
from wandb.integration.keras import WandbCallback
import tensorflow_datasets as tfds
import datetime
import socket
import os
from PIL import Image
import dill


class args:
    wab = True
    n_run = 5
    command = "train"
    lmbda = float(0.8)
    alpha = float(0.8)
    epsilon = float(0.0001)
    learning_rate = 0.002
    weight_decay = 1e-6
    bestmodelW = "./modzE/"
    batch_size = int(128)
    # train_image_Size=(int(64),int(64))
    epochs = int(500)
    preprocess_threads = int(4)
    precision_policy = None
    check_numerics = None
    ScaleComp = 3
    verbose = 1
    model_path = "os2024MS"
    tT = datetime.datetime.today().strftime("%Y_%m_%d_%H_%M_%S")
    ind = 0
    tsplit = 0.00
    osc = 3
    wide = 4

    use_cpu = False
    save_transforms = True
    display_output = True
    disp_every_n = 20

arg_out_prmpt = f'Runs: {args.n_run}'
arg_out_prmpt += f'\nEpochs: {args.epochs}'
arg_out_prmpt += f'\nUseWanDB: {args.wab}'
arg_out_prmpt += f'\nUseCPU: {args.use_cpu}'
arg_out_prmpt += f'\nSave Transforms: {args.save_transforms}'
arg_out_prmpt += f'\nDisplay Results: {args.display_output}'
arg_out_prmpt += f'\nLambda: {args.lmbda}'
arg_out_prmpt += f'\nAlpha: {args.alpha}'
print(arg_out_prmpt)
args.save_name = input("Input this run's name (e.g., modified-loss, penis2, cheesy_bread, etc.)").replace(' ', '_')


if args.use_cpu:
    tf.config.experimental.set_visible_devices([], 'GPU')

def compressTest(testimgDir, model, wab=False):
    imgs = [testimgDir + '/' + x for x in os.listdir(testimgDir) if
            x.endswith('.png') or x.endswith('.tiff') or x.endswith('.jpg')]
    name = testimgDir.split('/')[-1]
    if name.lower() == 'test':
        name = testimgDir.split('/')[-2] + '_' + name
    A_bpp = []
    A_mse = []
    # A_psnr = []
    # A_ssim = []
    # A_msssim=[]
    # A_msssim_db = []

    for im in imgs:
        # print(im)
        """Compresses an image."""
        x = Image.open(im)
        if x.mode == 'RGB':
            tensors = model.compress(x)

            # # Write a binary file with the shape information and the compressed string.
            packed = tfc.PackedTensors()
            packed.pack(tensors)
            # with open(args.output_file, "wb") as f:
            # f.write(packed.string)

            x_hat = model.decompress(*tensors)
            # Cast to float in order to compute metrics.
            x = tf.cast(x, tf.float32)
            x_hat = tf.cast(x_hat, tf.float32)
            mse = tf.reduce_mean(tf.math.squared_difference(x, x_hat))
            # psnr = tf.squeeze(tf.image.psnr(x, x_hat, 255))
            # ssim = tf.squeeze(tf.image.ssim(x, x_hat, max_val=255))
            # msssim = tf.squeeze(tf.image.ssim_multiscale(x, x_hat, 255))
            # msssim_db = -10. * tf.math.log(1 - msssim) / tf.math.log(10.)

            # The actual bits per pixel including entropy coding overhead.
            num_pixels = tf.reduce_prod(tf.shape(x)[:-1])
            bpp = len(packed.string) * 8 / num_pixels
            # print({
            #           f"{imgname} :: Mean squared error: {mse:0.4f} PSNR (dB):, {psnr:0.2f} SSIM: {ssim:0.4f} Multiscale SSIM: {msssim:0.4f} Multiscale SSIM (dB): {msssim_db:0.2f} Bits per pixel: {bpp:0.4f}"})
            # if wab:
            #     wandb.log({f"{imgname} Mean squared error: {mse:0.4f}", f"{imgname} PSNR (dB):, {psnr:0.2f}",
            #                f"{imgname} SSIM: {ssim:0.4f}", f"{imgname} Multiscale SSIM: {msssim:0.4f}",
            #                f"{imgname} Multiscale SSIM (dB): {msssim_db:0.2f}", f"{imgname} Bits per pixel: {bpp:0.4f}"})
            A_bpp.append(bpp)
            A_mse.append(mse)
            # A_psnr.append(psnr)
            # A_ssim.append(ssim)
            # A_msssim.append(msssim)
            # A_msssim_db.append(msssim_db)
        elif name[-4:] != '_rgb':
            name = name + '_rgb'
    A_bpp = np.mean(A_bpp)
    A_mse = np.mean(A_mse)
    # A_psnr = np.mean(A_psnr)
    # A_ssim = np.mean(A_ssim)
    # A_msssim= np.mean(A_msssim)
    # A_msssim_db = np.mean(A_msssim_db)
    print(
        f"{name} :: Mean squared error: {A_mse:0.4f} PSNR (dB):, {A_psnr:0.2f} SSIM: {A_ssim:0.4f} Multiscale SSIM: {A_msssim:0.4f} Multiscale SSIM (dB): {A_msssim_db:0.2f} Bits per pixel: {A_bpp:0.4f}")
    if wab:
        wandb.log({f"{name} Mean squared error": A_mse, f"{name} PSNR (dB)": A_psnr, f"{name} SSIM": A_ssim,
                   f"{name} Multiscale SSIM": A_msssim, f"{name} Multiscale SSIM (dB)": A_msssim_db,
                   f"{name} Bits per pixel": A_bpp})

class DisplayCompressedOutputCallback(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % args.disp_every_n == 0:
            test_img = Image.open('/home/kevin/Research/DB/clic2021/1/1a01a830fafeea261656b5d79e28d509.png').convert('RGB').resize((320, 320), Image.LANCZOS)
            test_img_np = np.array(test_img, dtype=np.float32)
            compressed_img = self.model.compress(test_img)
            decompressed_img = self.model.decompress(*compressed_img)
            analysis = self.model.analysis_transform(np.array([test_img_np]))[0]
            synthesis = self.model.synthesis_transform(np.array([analysis]))[0]
            fig, axis = plt.subplots(2, 3)
            axis[0, 0].imshow(test_img)
            axis[0, 0].set_title("Original", fontsize=10, fontweight='bold')

            axis[0, 1].imshow(analysis)
            axis[0, 1].set_title("Analysis", fontsize=10, fontweight='bold')
            axis[0, 2].imshow(np.uint8(synthesis))
            axis[0, 2].set_title("Synthesis", fontsize=10, fontweight='bold')

            axis[1, 0].imshow(decompressed_img)
            axis[1, 0].set_title("Comp>Decomp", fontsize=10, fontweight='bold')
            # axis[1, 1].imshow(compressed_img)
            axis[1, 1].set_title("Comp Only", fontsize=10, fontweight='bold')

            axis[1, 2].text(0, .5, s=f'Name: {args.save_name}\nEpoch: {epoch}\nLambda: {args.lmbda}\nAlpha: {args.alpha}')
            axis[1, 2].axis('off')
            plt.show()


def mod(data_set, args, modz='test'):
    """Instantiates and trains the model."""
    if args.precision_policy:
        tf.keras.mixed_precision.set_global_policy(args.precision_policy)
    if args.check_numerics:
        tf.debugging.enable_check_numerics()
    args.train_path = "./tmp/" + modz
    args.model_path = modz

    # if modz == 'oscar2024MS':
    model = os2024EdgeComp.Oscar2024Model(args.lmbda, args.alpha, args.osc, args.input_shape, args.max, args.epsilon,
                                    args.ScaleComp)
    # if modz =='test':
    #    return
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=args.learning_rate, weight_decay=args.weight_decay), )

    spath = args.bestmodelW + modz + '/' + args.tT + '/'
    call = [
        tf.keras.callbacks.TerminateOnNaN(),
        tf.keras.callbacks.TensorBoard(
            log_dir=args.train_path,
            histogram_freq=1, update_freq="epoch"),
    ]
    if args.wab:
        call.append(WandbCallback(save_model=True))
    if args.display_output:
        call.append(DisplayCompressedOutputCallback())

    model.summary()
    model.fit(
        data_set,
        epochs=args.epochs,
        callbacks=call,
        verbose=int(args.verbose),
    )
    return model, spath



# train, datainfo = tfds.load(  # testset,
#     "eurosat/all",
#     with_info=True, batch_size=args.batch_size, shuffle_files=True, as_supervised=False)
# dataset = train['train'].map(lambda i: tf.cast(i['sentinel2'], dtype=tf.float32))
train, datainfo = tfds.load("clic2021", with_info=True, batch_size=args.batch_size, shuffle_files=True)
# dataset = train["train"].map(lambda i: tf.cast(tf.image.resize(i['image'], [128,128]), dtype=np.float32))
dataset = train["train"].map(lambda i: tf.cast(tf.image.resize(i['image'], [128,128]), dtype=np.float32))
dataset_np = tfds.as_numpy(dataset)
# t_max = []
t_max = [255.]
# for batch in dataset_np:
#     t_max.append(np.max(batch, axis=(0, 1, 2)))
args.max = 2 ** np.ceil(np.log2(np.max(t_max)))  # find the closet power of 2 that encompases the max seen
# args.input_shape = datainfo.features['sentinel2'].shape  # sentinal2
# args.input_shape = datainfo.features.shape['image']
args.input_shape = (320, 320, 3)
file_name = 'model_args'
dill.dump(args, open(file_name, 'wb'))


i_d = 0
while i_d < args.n_run:
    try:
        print(f'Run {i_d + 1} of {args.n_run}, Epochs: {args.epochs}')
        mod_ls = 'oscar2025'
        mdz = mod_ls + args.save_name
        if args.wab:
            wandb.login()
            wandb.init(project='25SPIE_EdgeCompression',
                       name=mdz,
                       entity="oscarunt",
                       config=
                       {
                           "Model": mdz,
                           "Time": args.tT,
                           "Computer": socket.gethostname(),
                           # "num_filters": args.num_filters,
                           "Number epochs": args.epochs,
                           "Compression Level": args.ScaleComp,
                           "Batch Size": args.batch_size,
                           "Training Image Size": args.input_shape,
                           "Preprocess Threads": args.preprocess_threads,
                       }
                       )
            wandb.config
        model, spath = mod(dataset, args, modz=mdz)
        # compressTest(testset,model,args.wab)

        if args.wab:
            wandb.save(glob_str=file_name)
            wandb.save(glob_str=spath + "checkpoint")
            wandb.save(glob_str=spath + ".data-00000-of-00001")
            wandb.save(glob_str=spath + ".index")
            wandb.finish(exit_code=None, quiet=None)
        # tf.keras.backend.clear_session()
        print(mdz + ' Done')


        # Save as tflites
        save_time = datetime.datetime.today().strftime("%Y%m%d%H%M")

        model.save(f'model-{args.save_name}r{i_d}e{args.epochs}lmbda{args.lmbda}alpha{args.alpha}-{save_time}')

        analysis = model.analysis_transform
        analysis.save(f'analysis/analysis-{args.save_name}r{i_d}e{args.epochs}lmbda{args.lmbda}alpha{args.alpha}-{save_time}')

        converter = tf.lite.TFLiteConverter.from_saved_model(f'analysis/analysis-{args.save_name}r{i_d}e{args.epochs}lmbda{args.lmbda}alpha{args.alpha}-{save_time}')
        tfmodel = converter.convert()
        with open(f'tflites/tfanalysis-{args.save_name}r{i_d}e{args.epochs}lmbda{args.lmbda}alpha{args.alpha}-{save_time}.tflite', 'wb') as f:
            f.write(tfmodel)

        synthesis = model.synthesis_transform
        synthesis.save(f'synthesis/synthesis-{args.save_name}r{i_d}e{args.epochs}lmbda{args.lmbda}alpha{args.alpha}-{save_time}')

        i_d += 1

    except InvalidArgumentError:
        print('Invalid argument error caught. Redoing run')
        continue

# print("Input shape: ", args.input_shape)
# print("Max: ", args.max)
#
# model = os2024MS.Oscar2024Model(args.lmbda, args.alpha, args.osc, args.input_shape, args.max, args.epsilon,
#                                     args.ScaleComp)
#
# model.save_weights('SPIE24CompressModel.h5', save_format='h5')

