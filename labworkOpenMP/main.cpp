#include <iostream>
#include <cmath>
#include <omp.h>
#include <chrono> 
#include <fstream>
#include <sstream>
#include <algorithm>
#include <boost/multiprecision/cpp_dec_float.hpp>

using namespace std;  
using namespace boost::multiprecision;

// ВЕЛИКІ ЧИСЛА (100 знаків)
using BigFloat = cpp_dec_float_100;

const BigFloat PI("3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679");
const BigFloat INV_SQRT_2PI = 1 / sqrt(2 * PI);

BigFloat gauss(BigFloat x) {
    BigFloat power = -(x * x) / 2;
    return INV_SQRT_2PI * exp(power);
}


string formatForExcel(double val) {
    ostringstream oss;
    oss << val;
    string s = oss.str();
    replace(s.begin(), s.end(), '.', ',');
    return s;
}

// Метод Сімпсона через OpenMP
BigFloat simpson_openmp(BigFloat a, BigFloat b, int N) {
    if (N % 2 != 0) N++;

    BigFloat h = (b - a) / N;
    BigFloat sum = gauss(a) + gauss(b);

#pragma omp parallel
    {
        BigFloat local_sum = 0;

#pragma omp for
        for (int i = 1; i < N; i++) {
            BigFloat x = a + i * h;
            if (i % 2 == 0) {
                local_sum += 2 * gauss(x);
            }
            else {
                local_sum += 4 * gauss(x);
            }
        }

#pragma omp critical
        {
            sum += local_sum;
        }
    }

    return (h / 3) * sum;
}

int main() {
    omp_set_num_threads(12);
    BigFloat a = -5.0;
    BigFloat b = 5.0;

    
    int N = 2000000;

    cout.precision(100);
    cout << "--- OpenMP INTEGRATION RESULTS ---" << endl;
    cout << "Interval: [" << a << ", " << b << "], N = " << N << endl;

    // Замір часу
    auto start_time = chrono::high_resolution_clock::now();

    BigFloat result = simpson_openmp(a, b, N);

    auto end_time = chrono::high_resolution_clock::now();
    chrono::duration<double> duration = end_time - start_time;

    cout << "Final Integral    : " << result << endl;
    cout << "Time taken        : " << duration.count() << " seconds" << endl;
    cout << "----------------------------------" << endl;

    // Експорт даних для графіка
    ofstream file("graph_data_openmp.csv");
    if (file.is_open()) {
        file << "X;Y\n";
        for (double x_val = -5.0; x_val <= 5.0; x_val += 0.1) {
            double y_val = (1.0 / sqrt(2.0 * 3.1415926535)) * exp(-(x_val * x_val) / 2.0);
            file << formatForExcel(x_val) << ";" << formatForExcel(y_val) << "\n";
        }
        file.close();
        cout << "SUCCESS: graph_data_openmp.csv was saved successfully (Excel formatted)!" << endl;
    }
    else {
        cout << "ERROR: Could not create CSV file!" << endl;
    }

    return 0;
}