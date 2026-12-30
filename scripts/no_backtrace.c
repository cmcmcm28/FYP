/* Replaces glibc's backtrace() with one that finds nothing. Built and preloaded by dicc_node_setup.sh.
 *
 * Why: for large temporary arrays, e.g. (a + 1000.0) / 1600.0, NumPy calls backtrace() to find out whether
 * it may reuse the temporary's memory. On the UM DICC GPU nodes (CentOS 7) that call crashes the job.
 * With 0 frames returned, NumPy skips the reuse and makes a new array: same values, a little more memory. */
int backtrace(void **b, int n) { return 0; }
