cmake_minimum_required(VERSION 3.22.1)
project(xnnshim C)
add_library(xnnshim SHARED xnn_shim.c)
# Play requires 16 KB page alignment for native libraries (Android 15+ devices).
target_link_options(xnnshim PRIVATE -Wl,-z,max-page-size=16384)
target_link_libraries(xnnshim log)
