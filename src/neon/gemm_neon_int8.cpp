// #include <arm_neon.h>
// #include <cstdint>

// void gemm_int8_neon(
//     int M, int N, int K,
//     const int8_t* A,
//     const int8_t* B,
//     int32_t* C)
// {
//     for (int i = 0; i < M; i++) {
//         for (int j = 0; j < N; j++) {

//             const int8_t* a = A + i*K;
//             const int8_t* b = B + j*K;

//             int32x4_t acc = vdupq_n_s32(0);

//             int k=0;
//             for (; k+16<=K; k+=16) {

//                 int8x16_t va = vld1q_s8(a+k);
//                 int8x16_t vb = vld1q_s8(b+k);

//                 acc = vdotq_s32(acc, va, vb);
//             }

//             int32_t sum =
//                 vgetq_lane_s32(acc,0)+
//                 vgetq_lane_s32(acc,1)+
//                 vgetq_lane_s32(acc,2)+
//                 vgetq_lane_s32(acc,3);

//             for (; k<K; k++)
//                 sum += (int)a[k]*(int)b[k];

//             C[i*N+j]=sum;
//         }
//     }
// }

#include <arm_neon.h>
#include <cstdint>

void gemm_int8_neon(
    int M, int N, int K,
    const int8_t* A,
    const int8_t* B,   // B[n][k]  (OS2 layout)
    int32_t* C)
{
    for (int i = 0; i < M; i += 4)
    {
        for (int j = 0; j < N; j += 4)
        {
            int32x4_t c00 = vdupq_n_s32(0);
            int32x4_t c01 = vdupq_n_s32(0);
            int32x4_t c02 = vdupq_n_s32(0);
            int32x4_t c03 = vdupq_n_s32(0);

            int32x4_t c10 = vdupq_n_s32(0);
            int32x4_t c11 = vdupq_n_s32(0);
            int32x4_t c12 = vdupq_n_s32(0);
            int32x4_t c13 = vdupq_n_s32(0);

            int32x4_t c20 = vdupq_n_s32(0);
            int32x4_t c21 = vdupq_n_s32(0);
            int32x4_t c22 = vdupq_n_s32(0);
            int32x4_t c23 = vdupq_n_s32(0);

            int32x4_t c30 = vdupq_n_s32(0);
            int32x4_t c31 = vdupq_n_s32(0);
            int32x4_t c32 = vdupq_n_s32(0);
            int32x4_t c33 = vdupq_n_s32(0);

            int k = 0;

            for (; k + 16 <= K; k += 16)
            {
                int8x16_t a0 = vld1q_s8(A + (i+0)*K + k);
                int8x16_t a1 = vld1q_s8(A + (i+1)*K + k);
                int8x16_t a2 = vld1q_s8(A + (i+2)*K + k);
                int8x16_t a3 = vld1q_s8(A + (i+3)*K + k);

                int8x16_t b0 = vld1q_s8(B + (j+0)*K + k);
                int8x16_t b1 = vld1q_s8(B + (j+1)*K + k);
                int8x16_t b2 = vld1q_s8(B + (j+2)*K + k);
                int8x16_t b3 = vld1q_s8(B + (j+3)*K + k);

                c00 = vdotq_s32(c00, a0, b0);
                c01 = vdotq_s32(c01, a0, b1);
                c02 = vdotq_s32(c02, a0, b2);
                c03 = vdotq_s32(c03, a0, b3);

                c10 = vdotq_s32(c10, a1, b0);
                c11 = vdotq_s32(c11, a1, b1);
                c12 = vdotq_s32(c12, a1, b2);
                c13 = vdotq_s32(c13, a1, b3);

                c20 = vdotq_s32(c20, a2, b0);
                c21 = vdotq_s32(c21, a2, b1);
                c22 = vdotq_s32(c22, a2, b2);
                c23 = vdotq_s32(c23, a2, b3);

                c30 = vdotq_s32(c30, a3, b0);
                c31 = vdotq_s32(c31, a3, b1);
                c32 = vdotq_s32(c32, a3, b2);
                c33 = vdotq_s32(c33, a3, b3);
            }

            auto hsum = [](int32x4_t v)
            {
                return vgetq_lane_s32(v,0) +
                       vgetq_lane_s32(v,1) +
                       vgetq_lane_s32(v,2) +
                       vgetq_lane_s32(v,3);
            };

            C[(i+0)*N + (j+0)] = hsum(c00);
            C[(i+0)*N + (j+1)] = hsum(c01);
            C[(i+0)*N + (j+2)] = hsum(c02);
            C[(i+0)*N + (j+3)] = hsum(c03);

            C[(i+1)*N + (j+0)] = hsum(c10);
            C[(i+1)*N + (j+1)] = hsum(c11);
            C[(i+1)*N + (j+2)] = hsum(c12);
            C[(i+1)*N + (j+3)] = hsum(c13);

            C[(i+2)*N + (j+0)] = hsum(c20);
            C[(i+2)*N + (j+1)] = hsum(c21);
            C[(i+2)*N + (j+2)] = hsum(c22);
            C[(i+2)*N + (j+3)] = hsum(c23);

            C[(i+3)*N + (j+0)] = hsum(c30);
            C[(i+3)*N + (j+1)] = hsum(c31);
            C[(i+3)*N + (j+2)] = hsum(c32);
            C[(i+3)*N + (j+3)] = hsum(c33);
        }
    }
}