#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>

#include "fir.h"
#include "fir_coeffs.h"

using namespace std;

// Read samples from a text file
vector<double> read_file(const char* filename)
{
    ifstream file(filename);
    vector<double> data;

    if (!file.is_open())
    {
        cerr << "Cannot open: " << filename << endl;
        return data;
    }

    double value;

    while (file >> value)
    {
        data.push_back(value);
    }

    return data;
}

int main()
{
    // 1. Load input and reference data
    vector<double> noisy =
        read_file("signal_data.txt");

    vector<double> clean =
        read_file("clean_data.txt");

    vector<double> python_output =
        read_file("filtered_data.txt");

    vector<double> coefficients =
        read_file("coeffs.txt");

    // 2. Check data validity
    if (noisy.empty() ||
        noisy.size() != clean.size() ||
        noisy.size() != python_output.size() ||
        coefficients.size() != NUM_TAPS ||
        noisy.size() <= 40)
    {
        cerr << "Invalid input data." << endl;
        return 1;
    }

    // Verify coefficient consistency
    for (int i = 0; i < NUM_TAPS; i++)
    {
        if (COEFFS[i] !=
            static_cast<float>(coefficients[i]))
        {
            cerr << "Coefficient mismatch." << endl;
            return 1;
        }
    }

    // 3. Execute FIR filter sample by sample
    vector<double> cpp_output;

    for (size_t i = 0; i < noisy.size(); i++)
    {
        float output =
            fir(static_cast<float>(noisy[i]));

        cpp_output.push_back(output);
    }

    // 4. Export C++ filtered output
    ofstream output_file("cpp_filtered_data.txt");

    output_file << fixed << setprecision(12);

    for (double value : cpp_output)
    {
        output_file << value << endl;
    }

    output_file.close();

    // 5. Compare C++ output against Python
    double max_error = 0.0;
    double sum_squared_error = 0.0;

    for (size_t i = 0; i < cpp_output.size(); i++)
    {
        double error =
            cpp_output[i] - python_output[i];

        max_error =
            max(max_error, abs(error));

        sum_squared_error += error * error;
    }

    double rmse = sqrt(
        sum_squared_error / cpp_output.size()
    );

    // 6. Calculate aligned SNR
    int delay = (NUM_TAPS - 1) / 2;

    int ref_start = 20;
    int ref_end =
        static_cast<int>(clean.size()) - 20;

    double p_signal = 0.0;
    double p_error = 0.0;

    for (int i = ref_start; i < ref_end; i++)
    {
        double reference = clean[i];

        double error =
            cpp_output[i + delay] - reference;

        p_signal += reference * reference;
        p_error += error * error;
    }

    double snr =
        10.0 * log10(p_signal / p_error);

    // 7. Display verification results
    cout << "C++ FIR FILTER VERIFICATION\n";
    cout << "--------------------------------\n";

    cout << "Number of taps: "
         << NUM_TAPS << endl;

    cout << "Processed samples: "
         << cpp_output.size() << endl;

    cout << scientific << setprecision(6);

    cout << "Maximum absolute error: "
         << max_error << endl;

    cout << "RMSE: "
         << rmse << endl;

    cout << fixed << setprecision(4);

    cout << "Output SNR: "
         << snr << " dB" << endl;

    // 8. Determine PASS or FAIL
    const double tolerance = 1e-5;

    bool match = max_error < tolerance;
    bool snr_pass = snr > 20.0;

    cout << "Python/C++ Match: "
         << (match ? "PASS" : "FAIL") << endl;

    cout << "SNR Requirement: "
         << (snr_pass ? "PASS" : "FAIL") << endl;

    if (match && snr_pass)
    {
        cout << "Overall Verification: PASS" << endl;
        return 0;
    }

    cout << "Overall Verification: FAIL" << endl;

    return 1;
}