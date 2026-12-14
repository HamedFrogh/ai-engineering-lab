/*
 * Host harness: runs the C engine over windows stored in a binary file and prints the int8 logits.
 * Used by the parity test and the CLI. Input file: N windows of int16 little-endian counts,
 * TRACKSIDE_WINDOW * TRACKSIDE_AXES values each, interleaved x,y,z.
 *
 *   trackside_host --info
 *   trackside_host windows.bin
 */
#include <stdio.h>
#include <string.h>

#include "trackside.h"

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--info") == 0) {
        printf("arena_bytes %u\n", (unsigned)trackside_arena_bytes());
        return 0;
    }
    if (argc != 2) {
        fprintf(stderr, "usage: %s windows.bin | --info\n", argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (f == NULL) {
        perror("open");
        return 1;
    }
    int16_t window[TRACKSIDE_WINDOW * TRACKSIDE_AXES];
    int8_t logits[TRACKSIDE_CLASSES];
    while (fread(window, sizeof(int16_t), TRACKSIDE_WINDOW * TRACKSIDE_AXES, f) ==
           TRACKSIDE_WINDOW * TRACKSIDE_AXES) {
        int cls = trackside_classify(window, logits);
        printf("%d", cls);
        for (int k = 0; k < TRACKSIDE_CLASSES; k++) {
            printf(" %d", logits[k]);
        }
        printf("\n");
    }
    fclose(f);
    return 0;
}
