# cmake -B build -Wall -DCMAKE_C_COMPILER=/usr/bin/gcc

cmake_minimum_required(VERSION 3.18)
project(DeploymentTesting)

include_directories(
	${PROJECT_SOURCE_DIR}/submodules/tflite-micro/tensorflow/lite/.
)

add_executable(deployenergyeff
	deployenergyeff.cc
)
