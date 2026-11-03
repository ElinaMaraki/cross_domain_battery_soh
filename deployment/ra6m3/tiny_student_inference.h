#ifndef TINY_STUDENT_INFERENCE_H
#define TINY_STUDENT_INFERENCE_H

#ifdef __cplusplus
extern "C" {
#endif

#define TINY_STUDENT_INPUT_LEN 51

/*
 * Target-domain forward pass used for Oxford deployment.
 * Input: 51 preprocessed features, as exported in test_vectors.h.
 * Returns predicted SOH as a fraction (e.g. 0.9 means 90%).
 * Uses shared static working buffers; calls must run one at a time.
 */
float tiny_student_predict_target(const float input[TINY_STUDENT_INPUT_LEN]);

#ifdef __cplusplus
}
#endif

#endif /* TINY_STUDENT_INFERENCE_H */
