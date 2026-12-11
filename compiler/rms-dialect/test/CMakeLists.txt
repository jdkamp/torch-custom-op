# ninja check-rms: rebuild rms-opt if needed, then run every test in this folder
# with lit (see lit.cfg.py).

# lit is a Python package; look in the active venv and in the project venv.
find_program(LIT_EXECUTABLE lit
  HINTS $ENV{VIRTUAL_ENV}/bin ${PROJECT_SOURCE_DIR}/../../.venv/bin)

if(NOT LIT_EXECUTABLE)
  message(WARNING "lit not found (pip install lit); check-rms is not available")
  return()
endif()

add_custom_target(check-rms
  # FileCheck comes from the same LLVM installation that MLIR was found in.
  COMMAND ${CMAKE_COMMAND} -E env LLVM_TOOLS_DIR=${LLVM_TOOLS_BINARY_DIR}
          ${LIT_EXECUTABLE} -v ${CMAKE_CURRENT_SOURCE_DIR}
  DEPENDS rms-opt
  USES_TERMINAL
  COMMENT "Running rms dialect tests")
