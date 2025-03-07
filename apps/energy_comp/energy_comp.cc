#include <cstdio>                    # Debugging with printf()
#include "libs/base/filesystem.h"
#include "libs/base/gpio.h"
#include "libs/base/led.h"
#include "libs/camera/camera.h"
#include "third_party/freertos_kernel/include/FreeRTOS.h"
#include "third_party/freertos_kernel/include/task.h"


constexpr char kModelPath[] =
	"/models/saved_models/spie24mscomp/tflite_files/tfanalysis-UnboundMSELoss-l0.8a0.8r0e500lmbda0.8alpha0.8-202404120300.tflite";

namespace coralmicro {
namespace {

[[noreturn]] void Main() {
	printf("Energy Efficient Compression");

	LedSet(Led::kStatus, true);
	



}

}  // namespace
}  // namespace coralmicro

extern "C" void app_main(void* param) {
	(void)param;
	coralmicro::Main();
}
