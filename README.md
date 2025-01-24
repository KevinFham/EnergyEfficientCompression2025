# Energy Efficient Compression 2025

Kevin and Ben learn how to use git

## Coral Micro Docs 

[Getting Started](https://coral.ai/docs/dev-board-micro/arduino/)

[Arduino API](https://coral.ai/docs/reference/micro/arduino/)


## Related Repos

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
