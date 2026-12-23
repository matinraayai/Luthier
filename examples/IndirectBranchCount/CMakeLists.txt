cmake_minimum_required(VERSION 3.21)

project(LuthierIndirectBranchCount LANGUAGES HIP)

set(CMAKE_HIP_STANDARD 20)

find_package(luthier REQUIRED)

luthier_create_offload_bundle(LuthierIndirectBranchCountObject IndirectBranchCount.hip
        DEVICE_OBJECT_LIBRARIES LuthierIndirectBranchCount_DEVICE_TARGETS)

target_link_libraries(LuthierIndirectBranchCountObject PUBLIC luthier::LuthierTooling)
foreach (_DEVICE_TARGET IN LISTS LuthierIndirectBranchCount_DEVICE_TARGETS)
    target_link_libraries(${_DEVICE_TARGET} PRIVATE luthier::LuthierTooling)
endforeach ()

add_library(LuthierIndirectBranchCount SHARED $<TARGET_OBJECTS:LuthierIndirectBranchCountObject>)
target_link_libraries(LuthierIndirectBranchCount PUBLIC luthier::LuthierTooling)
