# OpenMP shim. Uses the real OpenMP runtime when the extension is compiled
# with OpenMP support (_OPENMP defined), otherwise falls back to serial values
# so that QmeQ can be built with compilers lacking OpenMP (e.g. Apple clang).

cdef extern from *:
    """
    #ifdef _OPENMP
    #include <omp.h>
    #define qmeq_omp_get_max_threads() omp_get_max_threads()
    #define qmeq_omp_get_thread_num() omp_get_thread_num()
    #else
    #define qmeq_omp_get_max_threads() 1
    #define qmeq_omp_get_thread_num() 0
    #endif
    """
    int omp_get_max_threads "qmeq_omp_get_max_threads" () nogil
    int omp_get_thread_num "qmeq_omp_get_thread_num" () nogil
