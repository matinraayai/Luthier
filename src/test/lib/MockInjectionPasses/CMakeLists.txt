if (${LLVM_LUTHIERMOCKINJECTIONPLUGIN_LINK_INTO_TOOLS})
    message(WARNING "Setting LLVM_LUTHIERMOCKINJECTIONPLUGIN_LINK_INTO_TOOLS=ON is not supported")
endif ()

add_llvm_library(LuthierMockInjectionPlugin MODULE
        MockInjectionPlugin.cpp
        MockInjectionPasses.cpp
        DISABLE_LLVM_LINK_LLVM_DYLIB
        PLUGIN_TOOL luthier-llc)

target_compile_definitions(LuthierMockInjectionPlugin
        PRIVATE AMD_INTERNAL_BUILD ${LLVM_DEFINITIONS})

target_compile_options(LuthierMockInjectionPlugin PRIVATE ${LUTHIER_RTTI_FLAG})

target_include_directories(LuthierMockInjectionPlugin PRIVATE
        ${LLVM_INCLUDE_DIRS}
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>")

target_link_libraries(LuthierMockInjectionPlugin PRIVATE LuthierAMDGPU)
