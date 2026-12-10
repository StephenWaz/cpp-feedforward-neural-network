cmake_minimum_required(VERSION 3.16)
project(ese327_project3 LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)

# Core network and classification metrics.
add_library(ese327_fnn src/neural_network.cpp src/metrics.cpp)
target_compile_features(ese327_fnn PUBLIC cxx_std_17)
target_include_directories(ese327_fnn PUBLIC include)

# Data loading and preprocessing shared by preparation and training.
add_library(ese327_data src/dataset.cpp src/preprocessing.cpp)
target_compile_features(ese327_data PUBLIC cxx_std_17)
target_include_directories(ese327_data PUBLIC include)

# Command-line tool for preparing inputs.
add_executable(prepare_dataset src/prepare_dataset.cpp)
target_link_libraries(prepare_dataset PRIVATE ese327_data)

# Mini-batch training and evaluation.
add_library(ese327_training src/training.cpp)
target_link_libraries(ese327_training PUBLIC ese327_fnn ese327_data)

# Command-line classifier for prepared matrices.
add_executable(train_fnn src/train_fnn.cpp)
target_link_libraries(train_fnn PRIVATE ese327_training)
if(WIN32)
    target_link_libraries(train_fnn PRIVATE psapi)
endif()

# Numerical, preprocessing, and training regression tests.
include(CTest)
if(BUILD_TESTING)
    add_executable(neural_network_tests tests/neural_network_tests.cpp)
    target_link_libraries(neural_network_tests PRIVATE ese327_fnn)
    add_test(NAME fnn_math COMMAND neural_network_tests math)
    add_test(NAME fnn_xor COMMAND neural_network_tests xor)
    set_tests_properties(fnn_math PROPERTIES FIXTURES_SETUP fnn_correctness)
    set_tests_properties(fnn_xor PROPERTIES FIXTURES_REQUIRED fnn_correctness)

    add_executable(preprocessing_tests tests/preprocessing_tests.cpp)
    target_link_libraries(preprocessing_tests PRIVATE ese327_data ese327_fnn)
    add_test(NAME preprocessing_leakage COMMAND preprocessing_tests)

    add_executable(training_tests tests/training_tests.cpp)
    target_link_libraries(training_tests PRIVATE ese327_training)
    add_test(NAME training_driver COMMAND training_tests)
endif()
