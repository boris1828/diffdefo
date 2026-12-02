# Throwaway headless experiments, built from the top-level CMakeLists (add_subdirectory after the diffpd target).
# They link the same module libraries as diffpd (the viewer is linked but never opens a window).
foreach(exe fd_theta chunk_stiffness_opt perf_bench ply_stiffness_opt)
    add_executable(${exe} ${exe}.cpp)
    target_link_libraries(${exe} PRIVATE diffpd_viewer diffpd_app)
    if(MSVC)
        target_compile_options(${exe} PRIVATE /bigobj) # diffpd.cpp includes every check header (C1128)
    endif()
    target_compile_definitions(${exe} PRIVATE OPT_RESULTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/results")
endforeach()
