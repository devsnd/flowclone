cmake_minimum_required(VERSION 3.14)
project(flowclone_whisper_stream LANGUAGES C CXX)

add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../../build/whisper.cpp" whisper)
add_executable(flowclone-whisper-stream worker.cpp)
target_compile_features(flowclone-whisper-stream PRIVATE cxx_std_17)
target_link_libraries(flowclone-whisper-stream PRIVATE whisper)
set_target_properties(flowclone-whisper-stream PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")