cmake_minimum_required(VERSION 3.21)

project(LuthierPrintfTest LANGUAGES HIP)

set(CMAKE_HIP_STANDARD 20)

find_package(luthier REQUIRED)

luthier_create_offload_bundle(LuthierPrintfTestObject PrintfTest.hip
        DEVICE_OBJECT_LIBRARIES LuthierPrintfTest_DEVICE_TARGETS)

target_link_libraries(LuthierPrintfTestObject PUBLIC luthier::LuthierTooling)
foreach (_DEVICE_TARGET IN LISTS LuthierPrintfTest_DEVICE_TARGETS)
    target_link_libraries(${_DEVICE_TARGET} PRIVATE luthier::LuthierTooling)
endforeach ()

add_library(LuthierPrintfTest SHARED $<TARGET_OBJECTS:LuthierPrintfTestObject>)
target_link_libraries(LuthierPrintfTest PUBLIC luthier::LuthierTooling)
