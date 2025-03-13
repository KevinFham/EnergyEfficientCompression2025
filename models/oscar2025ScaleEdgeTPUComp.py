import sys

from absl.flags import argparse_flags
import tensorflow as tf
import tensorflow_compression as tfc


def read_png(filename):
  """Loads a PNG image file."""
  string = tf.io.read_file(filename)
  return tf.image.decode_image(string, channels=3)

def write_png(filename, image):
  """Saves an image to a PNG file."""
  string = tf.image.encode_png(image)
  tf.io.write_file(filename, string)

class AnalysisTransform(tf.keras.Model):
  """The analysis transform."""
  def __init__(self, i,ch):
    super().__init__(name="Analysis" + str(i))
    # self.Sconv0 = tfc.SignalConv2D(
    #   2*ch, (3, 3), name="Conv2d_0", corr=True, strides_down=1,
    #   padding="same_zeros", use_bias=True,
    #   activation=tfc.GDN(name="gdn_0"))
    # self.Sconv1 = tfc.SignalConv2D(
    #   12, (9, 9), name="Conv2d_1", corr=True, strides_down=2,
    #   padding="same_zeros", use_bias=True,
    #   activation=tfc.GDN(name="gdn_1"))
    # self.Sconv2 = tfc.SignalConv2D(
    #   8, (5, 5), name="Conv2d_2", corr=True, strides_down=2,
    #   padding="same_zeros", use_bias=True,
    #   activation=tfc.GDN(name="gdn_2"))
    # self.Sconv3 = tfc.SignalConv2D(
    #   3, (3, 3), name="Conv2d_3", corr=True, strides_down=2,
    #   padding="same_zeros", use_bias=True,
    #   activation=tfc.GDN(name="gdn_3"))
    self.Sconv0 = tf.keras.layers.Conv2D(
      2 * ch, (3, 3), name="Conv2d_0", padding="same")
    self.Sconv1 = tf.keras.layers.Conv2D(
      12, (9, 9), name="Conv2d_1",
      padding="same", strides=2)
    # downsample 2
    self.Sconv2 = tf.keras.layers.Conv2D(
      8, (5, 5), name="Conv2d_2", padding="same", strides=2)
    # downsample 2
    self.Sconv3 = tf.keras.layers.Conv2D(
      3, (3, 3), name="Conv2d_3", padding="same", strides=2)

  @tf.function
  def depth_to_space(self, x, block_size: int):
    height, width, channels = tf.shape(x)[1], tf.shape(x)[2], tf.shape(x)[3]
    reshape = tf.reshape(x, [-1, height, width, block_size, block_size, channels // (block_size * block_size)])
    trans = tf.transpose(reshape, [0, 1, 2, 3, 4, 5])
    return tf.reshape(trans, [-1, height * block_size, width * block_size, channels // (block_size * block_size)])

  def call(self, x):
    #x = tf.keras.layers.Lambda(lambda x: x / 255.)(x)
    x = tf.cast(x, dtype=tf.float32)
    x = self.Sconv0(x)
    x = self.Sconv1(x)
    x = self.depth_to_space(x, block_size=2)
    # x = tf.nn.depth_to_space(x, 2)
    x = self.Sconv2(x)
    x = self.depth_to_space(x, block_size=2)
    # x = tf.nn.depth_to_space(x, 2)
    x = self.Sconv3(x)
    # x = tfc.layers.SoftRoundConditionalMean()(x)
    return x
class scaleCompressor(tf.keras.Model):
  def __init__(self,compScale,ch):
    super().__init__(name="scaleCompressor")
    self.Analysis = []
    for i in range(compScale):
      self.Analysis.append(AnalysisTransform(i,ch))
  def call(self,x):
    #normalize -1:1
    #x = tf.keras.layers.Lambda(lambda x: x / 127.5 - 1 )(x)
    for layer in self.Analysis:
      x = layer(x)
    return x

class SynthesisTransform(tf.keras.Model):
  """The synthesis transform."""
  def __init__(self, i,ch):
    super().__init__(name="Synthesis" + str(i))
    # self.Sconv0 = tfc.SignalConv2D(
    #   6, (5, 5), name="iConv2d_0", corr=True, strides_up=1,
    #   padding="same_zeros", use_bias=True,
    #   activation=tfc.GDN(name="igdn_0"))
    # self.Sconv1 = tfc.SignalConv2D(
    #   3, (3, 3), name="iConv2d_1", corr=True, strides_up=2,
    #   padding="same_zeros", use_bias=True,
    #   activation=tfc.GDN(name="igdn_1"))
    # self.Sconv2 = tfc.SignalConv2D(
    #   12, (9, 9), name="iConv2d_2", corr=True, strides_up=2,
    #   padding="same_zeros", use_bias=True,
    #   activation=tfc.GDN(name="igdn_2"))
    # self.Sconv3 = tfc.SignalConv2D(
    #   ch, (3, 3), name="iConv2d_4", corr=True, strides_up=2,
    #   padding="same_zeros", use_bias=True,
    #   activation=tfc.GDN(name="igdn_4"))
    self.Sconv0 = tf.keras.layers.Conv2DTranspose(
      6, (5, 5), name="iConv2d_0", padding="same")
    self.Sconv1 = tf.keras.layers.Conv2DTranspose(
      3, (3, 3), name="iConv2d_1", strides=2,
      padding="same")
    self.Sconv2 = tf.keras.layers.Conv2DTranspose(
      12, (9, 9), name="iConv2d_2", strides=2,
      padding="same")
    self.Sconv3 = tf.keras.layers.Conv2DTranspose(
      ch, (3, 3), name="iConv2d_4", strides=2,
      padding="same")

  @tf.function
  def space_to_depth(self, x, block_size: int):
    height, width, channels = tf.shape(x)[1], tf.shape(x)[2], tf.shape(x)[3]
    reshape = tf.reshape(x, [-1, height // block_size, block_size, width // block_size, block_size, channels])
    trans = tf.transpose(reshape, [0, 1, 2, 3, 4, 5])
    return tf.reshape(trans, [-1, height // block_size, width // block_size, channels * block_size * block_size])

  def call(self, x):
    #x = tf.keras.layers.Lambda(lambda x: x / 255.)(x)
    x = self.Sconv0(x)
    x = self.Sconv1(x)
    x = self.space_to_depth(x, 2)
    # x = tf.nn.space_to_depth(x, 2)
    x = self.Sconv2(x)
    x = self.space_to_depth(x, 2)
    # x = tf.nn.space_to_depth(x, 2)
    x = self.Sconv3(x)
    # x = tfc.layers.SoftRoundConditionalMean()(x)
    return x

class scaleDecompressor(tf.keras.Model):
  def __init__(self,compScale,ch):
    super().__init__(name="scaleDecompressor")
    self.Synthesis = []
    for i in range(compScale):
       self.Synthesis.append(SynthesisTransform(i,ch))
  def call(self,x):
    for layer in self.Synthesis:
      x = layer(x)
    #x = tf.keras.layers.Lambda(lambda x: (x + 1) * 255)(x)
    return x

class Oscar2025Model(tf.keras.Model):
  """Main model class."""

  def __init__(self, lmbda,alpha, osc, inputshape, max, epsilon, compScale=2):
    super().__init__()
    self.lmbda = lmbda
    self.alpha = alpha
    self.analysis_transform = scaleCompressor(compScale, ch=inputshape[-1])
    self.synthesis_transform = scaleDecompressor(compScale, ch=inputshape[-1])
    self.prior = tfc.NoisyDeepFactorized(batch_shape=(3,))
    self.max = max
    self.epsilon = epsilon
    self.osc = osc
    self.entropy_model = tfc.ContinuousBatchedEntropyModel(self.prior, range_coder_precision=16,coding_rank=self.osc, compression=True)
    self.build((None, inputshape[0], inputshape[1], inputshape[2]))
    # self.pixshuffle =tf.nn.depth_to_space()

  def call(self, x, training):
    """Computes rate and distortion losses."""
    entropy_model = tfc.ContinuousBatchedEntropyModel(
         self.prior, coding_rank=self.osc, compression=False)
    # x = tf.keras.layers.Rescaling(scale = 1./(0.5*self.max), offset = -1 )(x)
    y = self.analysis_transform(x)
    #print(y.shape)
    y_hat, bits = entropy_model(y, training=training)
    x_hat = self.synthesis_transform(y_hat)
    # Total number of bits divided by total number of pixels.
    num_pixels = tf.cast(tf.reduce_prod(tf.shape(x)), bits.dtype)
    bpp = tf.reduce_sum(bits) / num_pixels
    #print("num_pixexls ",num_pixels," BPP ",bpp)
    # Mean squared error across pixels.
    mse = tf.reduce_mean(tf.math.squared_difference(x, x_hat))
    mse = tf.cast(mse, bpp.dtype)
    mae = tf.reduce_mean(tf.abs(tf.math.subtract(x, x_hat)))
    mae = tf.cast(mae, bpp.dtype)
    psnr = tf.squeeze(tf.image.psnr(x, x_hat, self.max))
    psnr = tf.cast(psnr,bpp.dtype)
    ssim = tf.cast(tf.squeeze(tf.image.ssim(x, x_hat, max_val=self.max)),bpp.dtype)
    # msssim = tf.squeeze(tf.image.ssim_multiscale(x, x_hat, 255,filter_size=7))
    # msssim_db = -10. * tf.math.log(1 - msssim) / tf.math.log(10.)
    # msssim = tf.cast(msssim, bpp.dtype)
    # msssim_db = tf.cast(msssim_db, bpp.dtype)
    # The rate-distortion Lagrangian.
    loss = bpp + self.lmbda * ( mse * ( 1 - self.alpha ) + mae * self.alpha )
    # loss = bpp + self.lmbda * mse
    return loss, bpp, mse,mae, psnr, ssim,bits,num_pixels#, msssim, msssim_db

  def train_step(self, x):
    with tf.GradientTape() as tape:
      loss, bpp, mse,mae, psnr, ssim,bits,num_pixels = self(x, training=True)#, msssim, msssim_db
    variables = self.trainable_variables
    gradients = tape.gradient(loss, variables)
    self.optimizer.apply_gradients(zip(gradients, variables))
    self.loss.update_state(loss)
    self.bpp.update_state(bpp)
    self.mse.update_state(mse)
    self.mae.update_state(mae)
    self.psnr.update_state(psnr)
    self.ssim.update_state(ssim)
    self.bits.update_state(bits)
    self.num_pixels.update_state(num_pixels)
    # self.msssim.update_state(msssim)
    # self.msssim_db.update_state(msssim_db)
    return {m.name: m.result() for m in [self.loss, self.bpp, self.mse,self.mae, self.psnr, self.ssim,self.bits,self.num_pixels]}#, self.msssim, self.msssim_db]}

  def test_step(self, x):
    loss, bpp, mse,mae, psnr, ssim,bits,num_pixels = self(x, training=False)#, msssim, msssim_db
    self.loss.update_state(loss)
    self.bpp.update_state(bpp)
    self.mse.update_state(mse)
    self.mae.update_state(mae)
    self.psnr.update_state(psnr)
    self.ssim.update_state(ssim)
    self.bits.update_state(bits)
    self.num_pixels.update_state(num_pixels)
    # self.msssim.update_state(msssim)
    # self.msssim_db.update_state(msssim_db)
    return {m.name: m.result() for m in [self.loss, self.bpp, self.mse,self.mae, self.psnr, self.ssim,self.bits,self.num_pixels]}#, self.msssim, self.msssim_db]}

  def predict_step(self, x):
    raise NotImplementedError("Prediction API is not supported.")

  def compile(self, **kwargs):
    super().compile(
        loss=None,
        metrics=None,
        loss_weights=None,
        weighted_metrics=None,
        **kwargs,
    )
    self.loss = tf.keras.metrics.Mean(name="loss")
    self.bpp = tf.keras.metrics.Mean(name="bpp")
    self.mse = tf.keras.metrics.Mean(name="mse")
    self.mae = tf.keras.metrics.Mean(name="mae")
    self.psnr = tf.keras.metrics.Mean(name="psnr")
    self.ssim = tf.keras.metrics.Mean(name="ssim")
    self.bits = tf.keras.metrics.Mean(name="bits")
    self.num_pixels = tf.keras.metrics.Mean(name="num_pixels")
    # self.msssim = tf.keras.metrics.Mean(name="msssim")
    # self.msssim_db = tf.keras.metrics.Mean(name="msssim_db")

  def fit(self, *args, **kwargs):
    retval = super().fit(*args, **kwargs)
    # After training, fix range coding tables.
    self.entropy_model = tfc.ContinuousBatchedEntropyModel(
        self.prior, coding_rank=3, compression=True)
    return retval

  @tf.function(input_signature=[
      tf.TensorSpec(shape=(None, None, None), dtype=tf.uint8),
  ])
  def compress(self, x):
    """Compresses an image."""
    # Add batch dimension and cast to float.
    x = tf.expand_dims(x, 0)
    x = tf.cast(x, dtype=self.compute_dtype)
    y = self.analysis_transform(x)
    # Preserve spatial shapes of both image and latents.
    x_shape = tf.shape(x)[1:-1]
    y_shape = tf.shape(y)[1:-1]
    return self.entropy_model.compress(y), x_shape, y_shape

  @tf.function(input_signature=[
      tf.TensorSpec(shape=(1,), dtype=tf.string),
      tf.TensorSpec(shape=(2,), dtype=tf.int32),
      tf.TensorSpec(shape=(2,), dtype=tf.int32),
  ])
  def decompress(self, string, x_shape, y_shape):
    """Decompresses an image."""
    y_hat = self.entropy_model.decompress(string, y_shape)
    x_hat = self.synthesis_transform(y_hat)
    # Remove batch dimension, and crop away any extraneous padding.
    x_hat = x_hat[0, :x_shape[0], :x_shape[1], :]
    # Then cast back to 8-bit integer.
    return tf.saturate_cast(tf.round(x_hat), tf.uint8)


def check_image_size(image, patchsize):
  shape = tf.shape(image)
  return shape[0] >= patchsize and shape[1] >= patchsize and shape[-1] == 3


def crop_image(image, patchsize):
  image = tf.image.random_crop(image, (patchsize, patchsize, 3))
  return tf.cast(image, tf.keras.mixed_precision.global_policy().compute_dtype)
