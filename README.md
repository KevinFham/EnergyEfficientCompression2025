# Energy Efficient Compression 2025

Kevin and Ben learn how to use git

## Setup

```sh
# Download and install python deps
git clone --recurse-submodules -j8 git@gitlab.com:oscar88/energyefficientcompression2025.git
conda create -n energy-compress python==3.10.*
conda activate energy-compress
cd energyefficientcompression2025 && bash setup.sh

# Build everything in ./build/
bash build.sh
```

## Upload to Coral Micro

Make sure your environment is active. The command is `conda activate energy-compress` 

### Energy Efficient Compression 2025

```sh
python3 scripts/flashtool.py -a energy_comp 

# Go to http://10.10.10.1/coral_micro_camera.html on browser to view camera stream
```

### Demo Code

```sh
# Detect Faces Example
python3 scripts/flashtool.py -e detect_faces

# Blink LED Example
python3 scripts/flashtool.py -e blink_led

# Button LED Example
python3 scripts/flashtool.py -e button_led
```

Use the Multicore Model Cascade Demo ([more](https://gitlab.com/oscar88/energyefficientcompression2025/-/tree/main/apps/multicore_model_cascade)):

```sh
# Flash the Coral Micro portion
python3 scripts/flashtool.py -a multicore_model_cascade

# While the Coral Micro is running, run:
python3 apps/multicore_model_cascade/multicore_model_cascade.py 
```

Use Camera Streaming over HTTP Demos ([HTTP](https://github.com/google-coral/coralmicro/tree/main/examples/camera_streaming_http) or [RPC](https://github.com/google-coral/coralmicro/tree/main/examples/camera_streaming_rpc)):

```sh
# Camera Streaming through HTTP
python3 scripts/flashtool.py -e camera_streaming_http --subapp camera_streaming_http_usb
# Go to http://10.10.10.1/coral_micro_camera.html on browser


# Camera streaming through RPC over HTTP (also transferring JSON/XML/etc. data)
pip install -r examples/camera_streaming_rpc/requirements.txt
python3 scripts/flashtool.py -e camera_streaming_rpc --subapp camera_streaming_rpc_usb

python3 examples/camera_streaming_rpc/camera_streaming_app.py --host_ip 10.10.10.1
```

## Reading from Serial

Recommended to use [Arduino](https://www.arduino.cc/en/software) Serial Monitor for reading serial soon after connecting via USB. It's not possible to read from serial immediately after connecting to USB using this method; the only way to do so is through the [Coral Micro's UART pins](https://coral.ai/docs/dev-board-micro/serial-console/#connect-with-linux), but we have not tested this

You can also run the `screen` command to read serial output through USB. If the program is given time to wait for a while, you can connect through serial before your main code runs:

```sh
screen /dev/ttyACM0 15200
```

## Getting TFLite Arena Size for `kTensorArenaSize`

[Netron](https://github.com/lutzroeder/netron) is a great analysis tool for TFLite models, but does not easily help with finding an adequate arena size.

Tensorflow provides a [generic benchmarking tool](https://github.com/tensorflow/tflite-micro/tree/main/tensorflow/lite/micro/tools/benchmarking) for analyzing TFLite models, which is where we find the right arena size:

```sh
git clone https://github.com/tensorflow/tflite-micro.git && cd tflite-micro

# This will install a bunch of python packages, so change your python environment as appropriate
make -f tensorflow/lite/micro/tools/make/Makefile BUILD_TYPE=default run_tflm_benchmark -j8 \
    GENERIC_BENCHMARK_MODEL_PATH=<path-to-your-tflite> \
    GENERIC_BENCHMARK_ARENA_SIZE=`expr 15 \* 1024`
```

Make sure that the name of the tflite file contains only alphanumeric characters, underscores, and other normal characters. In my experience, it does not like dashes (`-`).

Whenever you run the `make` command, you're looking to see how many bytes the tflite file requests in which your arena size will need to be larger than this number.

![Screenshot of console displaying requested, available, and missing bytes for the benchmarked tflite file](/images/arena_too_small.png)

If you are successful in choosing a big enough arena size, the tool will display a summary of bytes used.

![Screenshot of console displaying the arena usage summary](/images/arena_success.png)

## Compiling a `.tflite` file to be compatible with the Edge TPU

Before you even make the TFLite model, be sure that your model's operations are compatible with the Edge TPU if you wish to fully utilize the it, otherwise it will only partially run on the Coral Micro's Edge TPU. It fully [supports](https://coral.ai/docs/edgetpu/models-intro/) TensorFlow Lite models with:
- Fully 8-bit quantized tensor parameters
- Tensors with constant size at compile time
- Model parameters with constant size at compile time
- Tensors within 1, 2, or 3 dimensions
- Operations supported by the EdgeTPU ([Compatible Operations Table](https://coral.ai/docs/edgetpu/models-intro/#supported-operations))

The [Coral Docs](https://coral.ai/docs/edgetpu/models-intro/#quantization) provide some resources for quantizing your model to 8-bit.

Note that the input and output tensors are fine to be `float` so long as tensor parameters are quantized. Additional quantize operations are added to convert from and to `float` which are run on the Micro Controller Unit (MCU) instead.

Unlike the Dev Board and Dev Board Mini which have CPUs, however, operations not run on the Edge TPU are sent to the [Dev Board Micro's MCU](https://coral.ai/docs/edgetpu/models-intro/#compiling) which can only support operations compatible with [TensorFlow Lite for Microcontrollers](https://ai.google.dev/edge/litert/microcontrollers/overview).

Download the Edge TPU [compiler](https://coral.ai/docs/edgetpu/compiler/):

```sh
curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo apt-key add -
echo "deb https://packages.cloud.google.com/apt coral-edgetpu-stable main" | sudo tee /etc/apt/sources.list.d/coral-edgetpu.list
sudo apt-get update
sudo apt-get install edgetpu-compiler
```

Compile the model:

```sh
edgetpu_compiler -s -d -o <output-folder> <tflite-file>
```

Read the summary to ensure you are satisfied with the resulting file. Ideally, all operations are mapped to use the Edge TPU and not unsupported:

![Screenshot of edgetpu_compiler results with most operators being unsupported](/images/edgetpu_summary.png)

Hopefully, it'll look more like this:

![Screenshot of edgetpu_compiler results with all operators being supported](/images/edgetpu_summary_success.png)

## Coral Micro Docs 

[Getting Started](https://coral.ai/docs/dev-board-micro/arduino/)

[Arduino API](https://coral.ai/docs/reference/micro/arduino/)

[Mendel Development Tool](https://coral.ai/docs/dev-board/mdt/) (Only for Dev Board and Dev Board Mini; Command line tool to communicate with a device running Mendel Linux)

[Edge TPU Compiler](https://coral.ai/docs/edgetpu/compiler/) (For compiling `.tflite` into a fiel compatible with the Coral Micro's Edge TPU)

## Related Repos

[Google Coral Micro Repo](https://github.com/google-coral/coralmicro) (Most repo content ripped from here)

[SPIE24MSComp](https://gitlab.com/oscar88/spie24mscomp) (Used on Coral USB Accelerator)

[CoralMicroStuff](https://github.com/KevinFham/CoralMicroStuff) (Arduino code and FreeRTOS stuff (in another branch))

[TFLite Micro Benchmarking Tool](https://github.com/tensorflow/tflite-micro/tree/main/tensorflow/lite/micro/tools/benchmarking) (Tensorflow provided TFLite analysis tool)

[torchOSCAR](https://gitlab.com/oscar88/torchoscar/-/blob/main/torchOscarCompression.py)

# Issues

### When Coral Micro cannot be found on `lsusb`

https://coral.ai/docs/dev-board-micro/arduino/#troubleshooting

### Uploading Code to the Coral Micro

1. Disable any serial connection to the Coral Micro (including Arduino Serial Monitor)

2. Upload Code (Python flashing or Arduino uploading)

3. Disconnect and reconnect the Coral Micro to USB-C

4. Connect to serial (either through `screen /dev/ttyACM0 115200` or Arduino Serial Monitor)

## Resources 

Getting Started with the Google Coral Dev Board Micro by DigiKey: https://www.youtube.com/watch?v=4KzWIJYnHW0

[Netron](https://github.com/lutzroeder/netron) (neural network visualizer): https://netron.app