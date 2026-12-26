
#include "fir.h"
#include "fir_coeffs.h"

float fir(float input)
{
    #pragma HLS PIPELINE II=1

    static float delay_line[NUM_TAPS] = {0};

    #pragma HLS ARRAY_PARTITION variable=delay_line complete dim=1

    // Shift the delay line in parallel
    SHIFT_LOOP:
    for (int i = NUM_TAPS - 1; i > 0; i--)
    {
        #pragma HLS UNROLL
        delay_line[i] = delay_line[i - 1];
    }

    delay_line[0] = input;

    // Multiply and accumulate
    float acc = 0.0f;

    MAC_LOOP:
    for (int i = 0; i < NUM_TAPS; i++)
    {
        #pragma HLS UNROLL
        acc += COEFFS[i] * delay_line[i];
    }

    return acc;
}
