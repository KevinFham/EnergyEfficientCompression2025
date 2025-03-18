#define ENABLE_HTTP_SERVER 1
#define DEBUG 0

#include <cstdio>
#include "libs/base/filesystem.h"
#include "libs/base/strings.h"
#include "libs/base/http_server.h"
#include "libs/base/led.h"
#include "libs/base/utils.h"
#include "libs/base/gpio.h"
#include "libs/camera/camera.h"
#include "libs/libjpeg/jpeg.h"
#include "libs/tensorflow/detection.h"
#include "libs/tensorflow/utils.h"
#include "libs/tpu/edgetpu_manager.h"
#include "libs/tpu/edgetpu_op.h"
#include "third_party/freertos_kernel/include/FreeRTOS.h"
#include "third_party/freertos_kernel/include/task.h"
#include "third_party/freertos_kernel/include/semphr.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_error_reporter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_interpreter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_mutable_op_resolver.h"

constexpr char kIndexFileName[] = "/coral_micro_camera.html";
constexpr char kCameraStreamUrlPrefix[] = "/camera_stream";
constexpr char kCompressedImagesPrefix[] = "/compressed_images";
constexpr char kModelPath[] =
	"/models/spie24mscomp/tflite_files/edgetpu/tflUINT8FULLanaly-TEST-EnergyEff-NoActivr1lmbda0.8alpha0.8-202503141847_edgetpu.tflite";
constexpr int kTensorArenaSize = 8 * 1024 * 1024;
STATIC_TENSOR_ARENA_IN_SDRAM(tensor_arena, kTensorArenaSize);
static int input_image_height;
static int input_image_width;
static int output_image_height;
static int output_image_width;
static SemaphoreHandle_t image_mutex;                         // Since we are writing to image_ptr and copying it to image_copy_ptr
static SemaphoreHandle_t compressed_image_mutex;
static std::vector<uint8_t> *image_ptr;
static std::vector<uint8_t> *compressed_image_ptr;
#if ENABLE_HTTP_SERVER
  static std::vector<uint8_t> *image_copy_ptr;                // Copy of image data used by HTTP server
  static std::vector<uint8_t> *compressed_image_copy_ptr;
#endif

namespace coralmicro {
namespace {

#if ENABLE_HTTP_SERVER

HttpServer::Content UriHandler(const char* uri) {
  // Send client page
  if (StrEndsWith(uri, "index.html") || StrEndsWith(uri, "coral_micro_camera.html")) {
    return std::string(kIndexFileName);
  }
  // Send client compressed camera stream at kCameraStreamUrlPrefix
  else if (StrEndsWith(uri, kCameraStreamUrlPrefix)) {

    std::vector<uint8_t> jpeg;
    CameraFrameFormat fmt{
      CameraFormat::kRgb,
      CameraFilterMethod::kBilinear,
      CameraRotation::k270,
      input_image_height,
      input_image_width,
      false,                  // Preserve ratio
      image_ptr->data(),      // Where image is saved
      true                    // Auto white balance
    };
    if (!CameraTask::GetSingleton()->GetFrame({fmt})) {
      printf("ERROR: Unable to get frame from camera\r\n");
      return {};
    }
    if (xSemaphoreTake(image_mutex, portMAX_DELAY) == pdTRUE){
      std::memcpy(
        image_copy_ptr->data(),
        image_ptr->data(),
        image_ptr->size()
      );
      xSemaphoreGive(image_mutex);
    }
    JpegCompressRgb(
      image_ptr->data(), 
      input_image_height, 
      input_image_width, 
      75,                       // Quality
      &jpeg
    );
    return jpeg;
  }
  // Send client compressed image data after inference at kCameraStreamUrlPrefix 
  else if (StrEndsWith(uri, kCompressedImagesPrefix)) {
    return {};
  }
  return {};
}

#endif

void Blink(unsigned int num, unsigned int delay_ms) {
  static bool on = false;
  for (unsigned int i = 0; i < num * 2; i++) {
    on = !on;
    if(on){ printf("blink %u of %u\r\n", i / 2 + 1, num); }
    coralmicro::LedSet(Led::kStatus, on);
    vTaskDelay(pdMS_TO_TICKS(delay_ms));
  }
}

[[noreturn]] void Main() {

  // Button Interrupt configure
  GpioConfigureInterrupt(
    Gpio::kUserButton, GpioInterruptMode::kIntModeFalling,
    [handle = xTaskGetCurrentTaskHandle()]() { xTaskResumeFromISR(handle); },
    50 * 1e3 //Debounce interval
  );

#if DEBUG
  Blink(25, 500);      // Provide some time to connect to serial
#else
  coralmicro::LedSet(Led::kStatus, true);
  vTaskSuspend(nullptr);
#endif

  printf("Energy Efficient Compression\r\n");
  image_mutex = xSemaphoreCreateMutex();
  compressed_image_mutex = xSemaphoreCreateMutex();
  if (image_mutex == NULL || compressed_image_mutex == NULL){
    printf("ERROR: Failed to create mutex locks");
    vTaskSuspend(nullptr);
  }

  printf("Starting Camera\r\n");
  CameraTask::GetSingleton()->SetPower(true);
  CameraTask::GetSingleton()->Enable(CameraMode::kStreaming);

  printf("Starting Inference Task\r\n");

  // Load model
  std::vector<uint8_t> model;
  if (!LfsReadFile(kModelPath, &model)) {
    printf("ERROR: Failed to load %s\r\n", kModelPath);
    vTaskSuspend(nullptr);
  }

  // Init TPU
  auto tpu_context = EdgeTpuManager::GetSingleton()->OpenDevice();
  if (!tpu_context) {
    printf("ERROR: Failed to get EdgeTpu context\r\n");
    vTaskSuspend(nullptr);
  }

  // Init ops
  tflite::MicroErrorReporter error_reporter;
  tflite::MicroMutableOpResolver<3> resolver;
  resolver.AddCustom(kCustomOp, RegisterCustomOp());
  resolver.AddDequantize();

  // Init TFLM interpreter
  tflite::MicroInterpreter interpreter(
    tflite::GetModel(model.data()), 
    resolver,
    tensor_arena, 
    kTensorArenaSize,
    &error_reporter
  );
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("ERROR: AllocateTensors() failed\r\n");
    vTaskSuspend(nullptr);
  }

  // Check model input tensor size
  if (interpreter.inputs().size() != 1) {
    printf("ERROR: Model must have only one input tensor\r\n");
    vTaskSuspend(nullptr);
  }

  // Configure model inputs/outputs + image
  auto* input_tensor = interpreter.input_tensor(0);
  auto* output_tensor = interpreter.output_tensor(0);
  input_image_height = input_tensor->dims->data[1];
  input_image_width = input_tensor->dims->data[2];
  output_image_height = output_tensor->dims->data[1];
  output_image_width = output_tensor->dims->data[2];
  printf("Input Tensor Dims: %ix%ix%i\r\n", input_image_height, input_image_width, input_tensor->dims->data[3]);
  printf("Output Tensor Dims: %ix%ix%i\r\n", output_image_height, output_image_width, output_tensor->dims->data[3]);
  image_ptr = new std::vector<uint8_t>(input_image_height * input_image_width *
    CameraFormatBpp(CameraFormat::kRgb));
  image_copy_ptr = new std::vector<uint8_t>(image_ptr->size());

  TfLiteTensor* tensor_latent = interpreter.output_tensor(0);

#if ENABLE_HTTP_SERVER
  printf("Starting HTTP Server\r\n");
  std::string usb_ip;
  if (GetUsbIpAddress(&usb_ip)) {
    printf("Serving on: http://%s\r\n", usb_ip.c_str());
  } else {
    printf("ERROR: Failed to get USB IP Address\r\n");
    vTaskSuspend(nullptr); 
  }
  HttpServer http_server;
  http_server.AddUriHandler(UriHandler);
  UseHttpServer(&http_server);
#endif

  // Inference w/ button control
  unsigned long dtime;
  unsigned long timestamp;
  unsigned long timestamp_prev;
  while (true){

    vTaskSuspend(nullptr);

    printf("Performing Inference\r\n");
    LedSet(Led::kUser, true);
    if (xSemaphoreTake(image_mutex, portMAX_DELAY) == pdTRUE){

      // Perform Inference 
      std::memcpy(
        tflite::GetTensorData<uint8_t>(input_tensor),
        image_copy_ptr->data(),
        image_copy_ptr->size()
      );

      timestamp_prev = xTaskGetTickCount() * (1000 / configTICK_RATE_HZ);
      if (interpreter.Invoke() != kTfLiteOk) {
        printf("ERROR: Inference failed\r\n");
        continue;
      }

      // Get Inference Data
      // std::memcpy(
      //   compressed_image_ptr->data(),
      //   output_tensor->data.uint8,
      //   sizeof(uint8_t) * output_image_height * output_image_width * output_tensor->dims->data[3]
      // );

      // printf("%u\r\n", sizeof(output_tensor->bytes));
      // printf("%u\r\n", sizeof(interpreter.typed_output_tensor<float>(0)));
      // printf("%i\r\n", interpreter.output_tensor(0)->bytes);    //equivalent to interpeter.output(0)->bytes
      
      auto t_type = interpreter.output_tensor(0)->type;
      int output_size = output_image_height * output_image_width * output_tensor->dims->data[3];
      if (t_type == 1) {    //float32
        
      }
      else if (t_type == 3) {   //uint8
        auto* latent = tflite::GetTensorData<std::vector<uint8_t>>(output_tensor);
        std::memcpy(                            //breaks probably
          compressed_image_ptr->data(),
          latent->data(),
          latent->size()
        );
        // printf("%u", compressed_image_ptr->data()[0]);
        // printf("%u", compressed_image_ptr->data()[1]);

      }
      else {
        printf("ERROR: Unsupported output tensor dtype\r\n");
      }
      
      // Calculate Inference time
      timestamp = xTaskGetTickCount() * (1000 / configTICK_RATE_HZ);
      dtime = timestamp - timestamp_prev;
      printf("Inference Time: %lu ms\r\n", dtime);

      xSemaphoreGive(image_mutex);
    }    

    LedSet(Led::kUser, false);
  }

  // Send Main to sleep
  vTaskSuspend(nullptr);
}

}  // namespace
}  // namespace coralmicro

extern "C" void app_main(void* param) {
  (void)param;
  coralmicro::Main();
}
