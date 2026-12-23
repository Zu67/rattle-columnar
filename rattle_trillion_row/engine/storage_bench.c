/* Sequential storage throughput. Prefers O_DIRECT; falls back to fadvise DONTNEED. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/stat.h>
#endif

static uint64_t nsec_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(int argc, char **argv) {
    size_t bytes = 256ULL * 1024ULL * 1024ULL;
    const char *path = "/tmp/rattle_trillion_storage.bin";
    if (argc > 1) bytes = strtoull(argv[1], NULL, 10);
    if (argc > 2) path = argv[2];
    size_t bs = 1024 * 1024;
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, bs) != 0) return 1;
    memset(buf, 0xA5, bs);

    int used_odirect = 1;
    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC | O_DIRECT, 0644);
    if (fd < 0) {
        used_odirect = 0;
        fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0644);
        if (fd < 0) {
            perror("open");
            return 1;
        }
    }
    uint64_t t0 = nsec_now();
    size_t left = bytes;
    while (left) {
        size_t n = left < bs ? left : bs;
        if (!used_odirect && (n % 4096)) n -= n % 4096 ? 0 : 0;
        ssize_t w = write(fd, buf, n);
        if (w <= 0) {
            perror("write");
            return 1;
        }
        left -= (size_t)w;
    }
    fsync(fd);
    uint64_t tw = nsec_now() - t0;

    lseek(fd, 0, SEEK_SET);
#if defined(POSIX_FADV_DONTNEED)
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    uint64_t t1 = nsec_now();
    left = bytes;
    while (left) {
        size_t n = left < bs ? left : bs;
        ssize_t r = read(fd, buf, n);
        if (r <= 0) {
            perror("read");
            return 1;
        }
        left -= (size_t)r;
        /* anti-DCE */
        ((volatile unsigned char *)buf)[0] ^= ((unsigned char *)buf)[1];
    }
    uint64_t tr = nsec_now() - t1;
    close(fd);
    unlink(path);
    double w_gbs = (double)bytes / ((double)tw * 1e-9) / 1e9;
    double r_gbs = (double)bytes / ((double)tr * 1e-9) / 1e9;
    printf("{\n");
    printf("  \"path\": \"%s\",\n", path);
    printf("  \"bytes\": %zu,\n", bytes);
    printf("  \"block_bytes\": %zu,\n", bs);
    printf("  \"o_direct\": %s,\n", used_odirect ? "true" : "false");
    printf("  \"write_ns\": %llu,\n", (unsigned long long)tw);
    printf("  \"read_ns\": %llu,\n", (unsigned long long)tr);
    printf("  \"write_gbs\": %.4f,\n", w_gbs);
    printf("  \"read_gbs\": %.4f,\n", r_gbs);
    printf("  \"note\": \"%s\"\n",
           used_odirect ? "O_DIRECT sequential; page cache bypassed"
                        : "O_DIRECT unavailable; posix_fadvise(DONTNEED) used; may still include cache effects");
    printf("}\n");
    free(buf);
    return 0;
}
