cmake_minimum_required(VERSION 3.21)

project(LuthierInstrCountLaunchOnly LANGUAGES HIP)

set(CMAKE_HIP_STANDARD 20)

find_package(luthier REQUIRED)

luthier_create_offload_bundle(LuthierInstrCountLaunchOnlyObject InstrCountLaunchOnly.hip
        DEVICE_OBJECT_LIBRARIES LuthierInstrCountLaunchOnly_DEVICE_TARGETS)

target_link_libraries(LuthierInstrCountLaunchOnlyObject PUBLIC luthier::LuthierTooling)
foreach (_DEVICE_TARGET IN LISTS LuthierInstrCountLaunchOnly_DEVICE_TARGETS)
    target_link_libraries(${_DEVICE_TARGET} PRIVATE luthier::LuthierTooling)
endforeach ()

add_library(LuthierInstrCountLaunchOnly SHARED $<TARGET_OBJECTS:LuthierInstrCountLaunchOnlyObject>)
target_link_libraries(LuthierInstrCountLaunchOnly PUBLIC luthier::LuthierTooling)
