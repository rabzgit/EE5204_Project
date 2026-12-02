/* Frozen first layer for LAST_LAYER builds (lives in flash). Placeholder values:
 * the deployed image is flashed with the server-pretrained weights. */
#include "fl_client.h"
#if LAST_LAYER
const float W1[HIDDEN * D_IN] = {0};
const float b1[HIDDEN] = {0};
#endif
