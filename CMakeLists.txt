cmake_minimum_required(VERSION 3.20)
project(Nightscape VERSION 0.1.0 LANGUAGES NONE)
find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
add_custom_target(check ALL
    COMMAND "${Python3_EXECUTABLE}" -m compileall -q nightscape fixtures
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
enable_testing()
add_test(NAME Nightscape
    COMMAND "${CMAKE_COMMAND}" -E env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 QT_QPA_PLATFORM=offscreen
        "${Python3_EXECUTABLE}" -m unittest discover -s tests -v)
set_tests_properties(Nightscape PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
install(DIRECTORY nightscape DESTINATION lib/nightscape FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
install(PROGRAMS packaging/linux/nightscape packaging/linux/nightscape-cli DESTINATION bin)
install(FILES packaging/linux/org.nightscape.Nightscape.desktop DESTINATION share/applications)
install(FILES packaging/linux/org.nightscape.Nightscape.xml DESTINATION share/mime/packages)
install(FILES packaging/linux/org.nightscape.Nightscape.svg DESTINATION share/icons/hicolor/scalable/apps)
install(FILES README.md IMPLEMENTATION_STATUS.md DESTINATION share/doc/nightscape)
install(DIRECTORY docs/ DESTINATION share/doc/nightscape FILES_MATCHING PATTERN "*.md" PATTERN "*.json")
