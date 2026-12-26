#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <iomanip>

#include "fir.h"

using namespace std;
using namespace std::chrono;

int main()
{
    // 1. Load original noisy input
    ifstream file("signal_data.txt");

    if (!file.is_open())
    {
        cerr << "Cannot open signal_data.txt" << endl;
        return 1;
    }

    vector<float> noisy;
    float value;

    while (file >> value)
    {
        noisy.push_back(value);
    }

    if (noisy.empty())
    {
        cerr << "Invalid input data." << endl;
        return 1;
    }

    // 2. Benchmark configuration
    const int repetitions = 1000;
    const int trials = 5;

    const size_t total_samples =
        noisy.size() * repetitions;

    vector<float> output(noisy.size());
    vector<double> execution_times;

    // 3. Warm-up
    for (float sample : noisy)
    {
        fir(sample);
    }

    // 4. Execute benchmark
    for (int trial = 0; trial < trials; trial++)
    {
        auto start = steady_clock::now();

        for (int repeat = 0;
             repeat < repetitions;
             repeat++)
        {
            for (size_t i = 0;
                 i < noisy.size();
                 i++)
            {
                output[i] = fir(noisy[i]);
            }
        }

        auto end = steady_clock::now();

        double elapsed =
            duration<double>(end - start).count();

        execution_times.push_back(elapsed);
    }

    // 5. Calculate median execution time
    sort(
        execution_times.begin(),
        execution_times.end()
    );

    double elapsed =
        execution_times[trials / 2];

    // 6. Calculate throughput
    double throughput =
        total_samples / elapsed / 1e6;

    double time_per_sample =
        elapsed / total_samples * 1e9;

    // 7. Display results
    cout << "C++ DIRECT-FORM FIR BENCHMARK\n";
    cout << "--------------------------------\n";

    cout << "Number of taps: "
         << NUM_TAPS << endl;

    cout << "Processed samples: "
         << total_samples << endl;

    cout << fixed << setprecision(6);

    cout << "Median execution time: "
         << elapsed << " s" << endl;

    cout << "Throughput: "
         << throughput << " MSPS" << endl;

    cout << "Time per sample: "
         << time_per_sample << " ns" << endl;

    // Keep the computed result observable
    cout << "Final output sample: "
         << output.back() << endl;

    return 0;
}