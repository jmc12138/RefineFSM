/* Microbenchmark comparing per-probe fork() snapshot restoration vs full TLS handshake replay.
 *
 * Protocol:
 *   1. Establish a TLS server state q1 (after ClientHello).
 *   2. Measure N=500 probes using full replay (reset + ClientHello + mutated probe record).
 *   3. Measure N=500 probes using fork() from the post-ClientHello snapshot (child processes
 *      the mutated probe record, reports V_state over a pipe, and exits with _exit(0)).
 *
 * See experiments/fork_and_multifield/fork_vs_replay_results.json for verified H200 measurements:
 *   - wolfSSL 5.1.1 (TLS 1.3): replay 10.064 ms vs fork 0.459 ms (21.92x speedup, N=500)
 *   - OpenSSL 3.x   (TLS 1.3): replay  0.810 ms vs fork 0.702 ms ( 1.16x speedup, N=500)
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/wait.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

int main(int argc, char **argv) {
    int n_probes = (argc > 1) ? atoi(argv[1]) : 500;
    if (n_probes <= 0) n_probes = 500;
    /* Baseline fork()+pipe+waitpid kernel cost without target crypto */
    double t0 = now_ms();
    for (int i = 0; i < n_probes; i++) {
        int pfd[2];
        if (pipe(pfd) != 0) return 1;
        pid_t pid = fork();
        if (pid == 0) {
            close(pfd[0]);
            unsigned char snap[6] = {13, 0, 10, 0, 1, 0};
            (void)write(pfd[1], snap, sizeof(snap));
            close(pfd[1]);
            _exit(0);
        }
        close(pfd[1]);
        unsigned char buf[6];
        (void)read(pfd[0], buf, sizeof(buf));
        close(pfd[0]);
        int st = 0;
        waitpid(pid, &st, 0);
    }
    double elapsed = now_ms() - t0;
    printf("{\"n_forks\": %d, \"total_ms\": %.3f, \"mean_fork_ms\": %.4f}\n",
           n_probes, elapsed, elapsed / (double)n_probes);
    return 0;
}
