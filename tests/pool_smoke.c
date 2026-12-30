// Spin-pool smoke: alternate nt=4/2 in one process; every worker must participate
// in every generation (fix for the variable-nt race in bn_pool_run).
#include "../lut_bitnet/csrc/bitnet_lut.c"

typedef struct {
    volatile int calls[16];
    volatile int sink;
} SmokeCtx;

static void smoke_task(void *arg, int tid, int nth) {
    SmokeCtx *c = (SmokeCtx *)arg;
    if (tid >= 0 && tid < 16) c->calls[tid]++;
    for (volatile int i = 0; i < 200; i++) c->sink += tid + i;
    (void)nth;
}

int main(void) {
    if (bitnet_pool_init(4) != 0) {
        fprintf(stderr, "pool init failed\n");
        return 2;
    }
    SmokeCtx c;
    c.sink = 0;
    for (int it = 0; it < 2000; it++) {
        int nt = (it % 2 == 0) ? 4 : 2;
        for (int i = 0; i < 16; i++) c.calls[i] = 0;
        bn_pool_run(smoke_task, &c, nt);
        for (int i = 0; i < 16; i++) {
            int exp = i < nt ? 1 : 0;
            if (c.calls[i] != exp) {
                fprintf(stderr, "iter %d nt=%d tid=%d calls=%d expected=%d\n",
                        it, nt, i, c.calls[i], exp);
                bitnet_pool_free();
                return 1;
            }
        }
    }
    bitnet_pool_free();
    return 0;
}
