#include "tiny_student_inference.h"
#include "model_weights.h"
#include <math.h>

/*
 * FP32 inference for TinyAdaptStudent target-domain path:
 * Conv1d(1->8,k=5,s=1) -> LeakyReLU
 * Conv1d(8->16,k=3,s=2) -> LeakyReLU
 * Conv1d(16->32,k=3,s=2) -> LeakyReLU
 * AdaptiveAvgPool1d(1)
 * Linear(32->16) -> LeakyReLU
 * Linear(16->32) -> LeakyReLU
 * Linear(32->1) -> Sigmoid
 *
 * Static buffers avoid placing several kilobytes of activations on the stack.
 * This implementation is intentionally simple and unoptimized for validation.
 */

static float conv1_out[TS_CONV1_OUT_CH][TS_CONV1_OUT_LEN];
static float conv2_out[TS_CONV2_OUT_CH][TS_CONV2_OUT_LEN];
static float conv3_out[TS_CONV3_OUT_CH][TS_CONV3_OUT_LEN];
static float pooled[TS_FEATURE_DIM];
static float mfc1_out[TS_ADAPTER_HIDDEN];
static float mfc2_out[TS_FEATURE_DIM];

static inline float leaky_relu(float x) {
    return (x >= 0.0f) ? x : (0.01f * x);
}

static float sigmoid_stable(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    }
    else {
        float e = expf(x);
        return e / (1.0f + e);
    }
}

float tiny_student_predict_target(const float input[TINY_STUDENT_INPUT_LEN]) {
    /* Conv1: PyTorch weight layout [out_ch, in_ch=1, kernel]. */
    for (int oc = 0; oc < TS_CONV1_OUT_CH; ++oc) {
        for (int t = 0; t < TS_CONV1_OUT_LEN; ++t) {
            float sum = TS_CONV1_BIAS[oc];
            for (int k = 0; k < TS_CONV1_KERNEL; ++k) {
                const int wi = oc * TS_CONV1_KERNEL + k;
                sum += TS_CONV1_WEIGHT[wi] * input[t + k];
            }
            conv1_out[oc][t] = leaky_relu(sum);
        }
    }

    /* Conv2: stride 2, weight layout [16, 8, 3]. */
    for (int oc = 0; oc < TS_CONV2_OUT_CH; ++oc) {
        for (int t = 0; t < TS_CONV2_OUT_LEN; ++t) {
            float sum = TS_CONV2_BIAS[oc];
            const int in_t = 2 * t;
            for (int ic = 0; ic < TS_CONV1_OUT_CH; ++ic) {
                for (int k = 0; k < TS_CONV2_KERNEL; ++k) {
                    const int wi = ((oc * TS_CONV1_OUT_CH + ic) * TS_CONV2_KERNEL) + k;
                    sum += TS_CONV2_WEIGHT[wi] * conv1_out[ic][in_t + k];
                }
            }
            conv2_out[oc][t] = leaky_relu(sum);
        }
    }

    /* Conv3: stride 2, weight layout [32, 16, 3]. */
    for (int oc = 0; oc < TS_CONV3_OUT_CH; ++oc) {
        for (int t = 0; t < TS_CONV3_OUT_LEN; ++t) {
            float sum = TS_CONV3_BIAS[oc];
            const int in_t = 2 * t;
            for (int ic = 0; ic < TS_CONV2_OUT_CH; ++ic) {
                for (int k = 0; k < TS_CONV3_KERNEL; ++k) {
                    const int wi = ((oc * TS_CONV2_OUT_CH + ic) * TS_CONV3_KERNEL) + k;
                    sum += TS_CONV3_WEIGHT[wi] * conv2_out[ic][in_t + k];
                }
            }
            conv3_out[oc][t] = leaky_relu(sum);
        }
    }

    /* AdaptiveAvgPool1d(1): mean across the final length (11). */
    for (int c = 0; c < TS_FEATURE_DIM; ++c) {
        float sum = 0.0f;
        for (int t = 0; t < TS_CONV3_OUT_LEN; ++t) {
            sum += conv3_out[c][t];
        }
        pooled[c] = sum / (float) TS_CONV3_OUT_LEN;
    }

    /* Target adapter: Linear(32 -> 16) + LeakyReLU. */
    for (int o = 0; o < TS_ADAPTER_HIDDEN; ++o) {
        float sum = TS_MFC1_BIAS[o];
        for (int i = 0; i < TS_FEATURE_DIM; ++i) {
            sum += TS_MFC1_WEIGHT[o * TS_FEATURE_DIM + i] * pooled[i];
        }
        mfc1_out[o] = leaky_relu(sum);
    }

    /* Target adapter: Linear(16 -> 32) + LeakyReLU. */
    for (int o = 0; o < TS_FEATURE_DIM; ++o) {
        float sum = TS_MFC2_BIAS[o];
        for (int i = 0; i < TS_ADAPTER_HIDDEN; ++i) {
            sum += TS_MFC2_WEIGHT[o * TS_ADAPTER_HIDDEN + i] * mfc1_out[i];
        }
        mfc2_out[o] = leaky_relu(sum);
    }

    /* SOH head: Linear(32 -> 1) + sigmoid. */
    float z = TS_TFC_BIAS[0];
    for (int i = 0; i < TS_FEATURE_DIM; ++i) {
        z += TS_TFC_WEIGHT[i] * mfc2_out[i];
    }

    return sigmoid_stable(z);
}
