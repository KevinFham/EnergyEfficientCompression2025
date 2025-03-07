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
# TODO: This might change depending on our development
python3 scripts/flashtool.py -a energy_comp 

python3 (host_code).py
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

Use the Multicore Model Cascade Demo ([more](https://gitlab.com/oscar88/energyefficientcompression2025/-/tree/main/apps/multicore_model_cascade))

```sh
# Flash the Coral Micro portion
python3 scripts/flashtool.py -a multicore_model_cascade

# While the Coral Micro is running, run:
python3 apps/multicore_model_cascade/multicore_model_cascade.py 
```

Use Camera Streaming over HTTP Demos ([HTTP](https://github.com/google-coral/coralmicro/tree/main/examples/camera_streaming_http) or [RPC](https://github.com/google-coral/coralmicro/tree/main/examples/camera_streaming_rpc))

```sh
# Camera Streaming through HTTP
python3 scripts/flashtool.py -e camera_streaming_http --subapp camera_streaming_http_usb
# Go to http://10.10.10.1/coral_micro_camera.html on browser


# Camera streaming through RPC over HTTP (also transferring JSON/XML/etc. data)
pip install -r examples/camera_streaming_rpc/requirements.txt
python3 scripts/flashtool.py -e camera_streaming_rpc --subapp camera_streaming_rpc_usb

python3 examples/camera_streaming_rpc/camera_streaming_app.py --host_ip 10.10.10.1
```

## Coral Micro Docs 

[Getting Started](https://coral.ai/docs/dev-board-micro/arduino/)

[Arduino API](https://coral.ai/docs/reference/micro/arduino/)

## Related Repos

[Google Coral Micro Repo](https://github.com/google-coral/coralmicro) (Most repo content ripped from here)

[SPIE24MSComp](https://gitlab.com/oscar88/spie24mscomp) (Used on Coral USB Accelerator)

[CoralMicroStuff](https://github.com/KevinFham/CoralMicroStuff) (Arduino code and FreeRTOS stuff (in another branch))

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