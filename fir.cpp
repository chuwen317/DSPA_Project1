#include "fir.h"
#include "fir_coeffs.h"

float fir(float input)
{
    // Delay-line storage
    static float delay_line[NUM_TAPS] = {0};

    // Shift previous samples
    for (int i = NUM_TAPS - 1; i > 0; i--)
    {
        delay_line[i] = delay_line[i - 1];
    }

    // Store current input sample
    delay_line[0] = input;

    // Multiply and accumulate
    float acc = 0.0f;

    for (int i = 0; i < NUM_TAPS; i++)
    {
        acc += COEFFS[i] * delay_line[i];
    }

    // Return one filtered output sample
    return acc;
}