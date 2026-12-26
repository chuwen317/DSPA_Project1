
#include "fir.h"
#include "fir_coeffs.h"

float fir(float input)
{
    #pragma HLS PIPELINE II=1

    static_assert(NUM_TAPS == 21, "Requires 21 taps");

    static float delay_line[NUM_TAPS] = {0};

    #pragma HLS ARRAY_PARTITION variable=delay_line complete dim=1

    // Parallel delay-line shifting
    SHIFT_LOOP:
    for (int i = NUM_TAPS - 1; i > 0; i--)
    {
        #pragma HLS UNROLL
        delay_line[i] = delay_line[i - 1];
    }

    delay_line[0] = input;

    // Exploit coefficient symmetry
    // Reduce 21 multiplications to 11
    float products[11];

    #pragma HLS ARRAY_PARTITION variable=products complete dim=1

    SYMMETRIC_MAC:
    for (int i = 0; i < 10; i++)
    {
        #pragma HLS UNROLL

        products[i] = COEFFS[i] *
            (delay_line[i] + delay_line[20 - i]);
    }

    // Centre coefficient
    products[10] = COEFFS[10] * delay_line[10];

    // Balanced adder tree
    float s1[6];
    float s2[3];
    float s3[2];

    #pragma HLS ARRAY_PARTITION variable=s1 complete dim=1
    #pragma HLS ARRAY_PARTITION variable=s2 complete dim=1
    #pragma HLS ARRAY_PARTITION variable=s3 complete dim=1

    // Level 1: 11 -> 6
    TREE_LEVEL_1:
    for (int i = 0; i < 5; i++)
    {
        #pragma HLS UNROLL
        s1[i] = products[2*i] + products[2*i+1];
    }

    s1[5] = products[10];

    // Level 2: 6 -> 3
    TREE_LEVEL_2:
    for (int i = 0; i < 3; i++)
    {
        #pragma HLS UNROLL
        s2[i] = s1[2*i] + s1[2*i+1];
    }

    // Level 3: 3 -> 2
    s3[0] = s2[0] + s2[1];
    s3[1] = s2[2];

    // Level 4: Final output
    return s3[0] + s3[1];
}
